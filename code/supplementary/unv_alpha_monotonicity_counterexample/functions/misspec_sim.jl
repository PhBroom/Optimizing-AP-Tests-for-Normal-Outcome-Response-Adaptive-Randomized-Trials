################################################################################
# misspec_sim.jl
# Standalone backend with the AP test and the randomization test (RT) in one
# file, which avoids duplicate @everywhere definitions. Three byte-identical
# copies (Optimization, alpha_inflation_misspec,
# unv_alpha_monotonicity_counterexample).
#
# Functions:
#   AP test:  _run_trial_batch_ap  → (Vector{Float64}, Vector{Int})
#   RT:       _run_trial_batch_randomization_test  → (Vector{Int},     Vector{Int})
#   Prior:    nig_posterior_match
#   Helper:   _make_batches
################################################################################

using Distributed
using Distributions, Random, Statistics
using StableRNGs

if nprocs() == 1
    n_workers = parse(Int, get(ENV, "JULIA_NUM_WORKERS", "12"))
    addprocs(n_workers)
end

@everywhere using Distributions, Random, Statistics
@everywhere using StableRNGs


################################################################################
# Shared worker helper functions
# (identical in the AP and RT backends)
################################################################################

@everywhere function convert_gamma_to_chisq(gpar)
    return (
        mu    = gpar.m,
        kappa = gpar.V,
        nu    = 2 * gpar.a,
        sigsq = gpar.b / gpar.a,
    )
end

# log(1 - exp(x)) for x < 0 (Maechler 2012), accurate on both sides of -log 2.
@everywhere @inline _log1mexp(x::Float64) = x > -0.6931471805599453 ? log(-expm1(x)) : log1p(-exp(x))

# Log-odds of P(mu1 > mu2) under the Welch-Satterthwaite t approximation. One
# tail evaluation: the smaller tail exactly (logcdf for t <= 0, logccdf for
# t > 0), the larger as log(1 - small). This equals logcdf - logccdf to a few
# ulp at about 0.6 of the cost and stays finite where the probability rounds to
# 0 or 1.
@everywhere function logit_pgreater_NIX(par1, par2)
    all(x -> isfinite(x) && x > 0, (par1.kappa, par2.kappa, par1.nu, par2.nu, par1.sigsq, par2.sigsq)) ||
        error("invalid posterior state: $par1, $par2")
    s1sq    = par1.sigsq / par1.kappa
    s2sq    = par2.sigsq / par2.kappa
    var_sum = s1sq + s2sq
    nu      = var_sum^2 / (s1sq^2 / par1.nu + s2sq^2 / par2.nu)
    t       = (par1.mu - par2.mu) / sqrt(var_sum)
    lo      = t <= 0 ? (l = logcdf(TDist(nu), t); l - _log1mexp(l)) :
                       (u = logccdf(TDist(nu), t); _log1mexp(u) - u)
    isfinite(lo) || error("non-finite AP log-odds (t = $t, nu = $nu)")
    return lo
end

@everywhere mutable struct PostState
    n::Int
    mean::Float64
    M2::Float64
end

@everywhere PostState() = PostState(0, 0.0, 0.0)

@everywhere @inline function reset_state!(s::PostState)
    s.n = 0; s.mean = 0.0; s.M2 = 0.0
    return s
end

@everywhere @inline function update_state!(s::PostState, y::Float64)
    s.n   += 1
    delta  = y - s.mean
    s.mean += delta / s.n
    s.M2   += delta * (y - s.mean)
    return s
end

@everywhere @inline function _posterior_from_state(prior, s::PostState)
    n = s.n
    n == 0 && return prior
    ybar = s.mean
    yss  = s.M2
    return (
        mu    = (prior.mu * prior.kappa + n * ybar) / (prior.kappa + n),
        kappa = prior.kappa + n,
        nu    = prior.nu + n,
        sigsq = (1 / (prior.nu + n)) * (
            prior.nu * prior.sigsq + yss +
            ((n * prior.kappa) / (n + prior.kappa)) * (ybar - prior.mu)^2
        ),
    )
end

# Welch two-sample t statistic (arm 1 minus arm 0), sample variances with
# n - 1. Defined for n_j >= 2 and a positive standard error. With N_init >= 4
# and continuous outcomes nothing else can occur, so anything else is an error.
@everywhere @inline function _tstat_welch(
    y1::AbstractVector{<:Real}, y2::AbstractVector{<:Real}
)
    n1 = length(y1); n2 = length(y2)
    (n1 >= 2 && n2 >= 2) || error("Welch t needs two outcomes per arm (n1 = $n1, n2 = $n2)")
    se2 = var(y1) / n1 + var(y2) / n2
    (isfinite(se2) && se2 > 0) || error("Welch t: standard error not positive and finite ($se2)")
    return (mean(y1) - mean(y2)) / sqrt(se2)
end

# Largest count C of re-randomized statistics at least as extreme as the
# observed one at which the test rejects: p = (1 + C)/(B + 1) <= alpha
# <=> C <= floor(alpha (B + 1)) - 1.
@everywhere @inline _randomization_test_c_max(alpha_level::Float64, n_randomizations::Int) =
    floor(Int, alpha_level * (n_randomizations + 1)) - 1

@everywhere function _split_by_a(
    y::AbstractVector{<:Real}, a::AbstractVector{<:Integer}
)
    n1 = count(==(1), a)
    n2 = length(a) - n1
    y1 = Vector{Float64}(undef, n1)
    y2 = Vector{Float64}(undef, n2)
    i1 = 0; i2 = 0
    @inbounds for k in eachindex(a, y)
        if a[k] == 1
            i1 += 1; y1[i1] = y[k]
        else
            i2 += 1; y2[i2] = y[k]
        end
    end
    return y1, y2
end

# Tempered log-odds: logit(pi^c) = c * logit(pi), with exponent c * i / (2T) in
# the tpp variant. The allocation probability is its logistic, so no clamp is
# needed.
@everywhere @inline function _temper_logodds(
    lo::Float64, tp::Float64, tpp::Int, i_for_tpp::Int, Tsize::Int
)
    return tpp == 0 ? tp * lo : tp * (i_for_tpp / (2.0 * Tsize)) * lo
end

@everywhere @inline _logistic(z::Float64) = 1.0 / (1.0 + exp(-z))


################################################################################
# AP test: core trial, same mathematics as TS_trial_ap_only in
# simulate_setup_ap_opt_robust.jl.
################################################################################

@everywhere function TS_trial_ap_only(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int = 0, decreasing::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)
    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    s1 = PostState()
    s2 = PostState()

    N1 = 0
    N2 = 0

    n1_init = N_init ÷ 2
    n2_init = N_init - n1_init
    assignments = vcat(fill(1, n1_init), fill(0, n2_init))
    shuffle!(rng, assignments)

    @inbounds for a in assignments
        if a == 1
            N1 += 1
            update_state!(s1, rand(rng, Normal(true_mu_1, true_sigma)))
        else
            N2 += 1
            update_state!(s2, rand(rng, Normal(true_mu_2, true_sigma)))
        end
    end

    upd_1_x = _posterior_from_state(par_1_x, s1)
    upd_2_x = _posterior_from_state(par_2_x, s2)
    ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, N_init, Tsize)
    if decreasing
        ap_logodds = -ap_logodds
    end
    allocation_prob_this = _logistic(ap_logodds)

    # The AP statistic logit(pi^c_{T+1,1}) is the final `ap_logodds` after the
    # loop (posterior after all T outcomes). run_in does not enter it.
    @inbounds for i in (N_init + 1):Tsize
        a = rand(rng) < allocation_prob_this ? 1 : 0

        if a == 1
            N1 += 1
            update_state!(s1, rand(rng, Normal(true_mu_1, true_sigma)))
        else
            N2 += 1
            update_state!(s2, rand(rng, Normal(true_mu_2, true_sigma)))
        end

        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)
        ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)
        if decreasing
            ap_logodds = -ap_logodds
        end
        allocation_prob_this = _logistic(ap_logodds)
    end

    return ap_logodds, N1
end


@everywhere function single_trial_ap_opt(
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int, decreasing::Bool,
    seed::Int,
)
    rng = StableRNG(seed)
    return TS_trial_ap_only(;
        Tsize=Tsize,
        true_mu_1=true_mu_1, true_mu_2=true_mu_2, true_sigma=true_sigma,
        par_1=par_1, par_2=par_2,
        tp=tp, N_init=N_init, run_in=run_in,
        tpp=tpp, decreasing=decreasing, rng=rng,
    )
end


@everywhere function _run_trial_batch_ap(
    seeds::AbstractVector{<:Integer},
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int, decreasing::Bool,
)
    nb   = length(seeds)
    res  = Vector{Float64}(undef, nb)
    res1 = Vector{Int}(undef, nb)

    @inbounds for j in 1:nb
        r, n1 = single_trial_ap_opt(
            Tsize, true_mu_1, true_mu_2, true_sigma,
            par_1, par_2, tp, N_init, run_in, tpp, decreasing,
            seeds[j],
        )
        res[j]  = r
        res1[j] = n1
    end

    return res, res1
end


################################################################################
# RT: core trial, same mathematics as
# simulate_setup_randomization_test_opt_robust.jl.
################################################################################

@everywhere function _ts_trial_unkv!(
    Y_vals::Vector{Float64},
    a_vals::Vector{Int};
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    tpp::Int, decreasing::Bool,
    rng::AbstractRNG,
)
    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    s1 = PostState()
    s2 = PostState()

    N1 = 0
    N2 = 0

    n1_init = N_init ÷ 2
    n2_init = N_init - n1_init
    assignments = vcat(fill(1, n1_init), fill(0, n2_init))
    shuffle!(rng, assignments)

    @inbounds for (i, a) in enumerate(assignments)
        if a == 1
            N1 += 1
            Y = rand(rng, Normal(true_mu_1, true_sigma))
            update_state!(s1, Y)
        else
            N2 += 1
            Y = rand(rng, Normal(true_mu_2, true_sigma))
            update_state!(s2, Y)
        end
        Y_vals[i] = Y
        a_vals[i] = a
    end

    upd_1_x = _posterior_from_state(par_1_x, s1)
    upd_2_x = _posterior_from_state(par_2_x, s2)
    ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, N_init, Tsize)
    if decreasing
        ap_logodds = -ap_logodds
    end
    allocation_prob_this = _logistic(ap_logodds)

    @inbounds for i in (N_init + 1):Tsize
        a = rand(rng) < allocation_prob_this ? 1 : 0
        if a == 1
            N1 += 1
            Y = rand(rng, Normal(true_mu_1, true_sigma))
            update_state!(s1, Y)
        else
            N2 += 1
            Y = rand(rng, Normal(true_mu_2, true_sigma))
            update_state!(s2, Y)
        end
        Y_vals[i] = Y
        a_vals[i] = a

        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)
        ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)
        if decreasing
            ap_logodds = -ap_logodds
        end
        allocation_prob_this = _logistic(ap_logodds)
    end

    return N1
end


@everywhere function _re_randomize!(
    Y_out::Vector{Float64},
    a_out::Vector{Int};
    Tsize::Int,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    tpp::Int, decreasing::Bool,
    population_init::Vector{Float64},
    rng::AbstractRNG,
)
    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    s1 = PostState()
    s2 = PostState()

    N1 = 0
    N2 = 0

    n1_init = N_init ÷ 2
    n2_init = N_init - n1_init
    assignments = vcat(fill(1, n1_init), fill(0, n2_init))
    shuffle!(rng, assignments)

    @inbounds for (i, a) in enumerate(assignments)
        Y = population_init[i]
        if a == 1
            N1 += 1
            update_state!(s1, Y)
        else
            N2 += 1
            update_state!(s2, Y)
        end
        Y_out[i] = Y
        a_out[i] = a
    end

    upd_1_x = _posterior_from_state(par_1_x, s1)
    upd_2_x = _posterior_from_state(par_2_x, s2)
    ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, N_init, Tsize)
    if decreasing
        ap_logodds = -ap_logodds
    end
    allocation_prob_this = _logistic(ap_logodds)

    @inbounds for i in (N_init + 1):Tsize
        a = rand(rng) < allocation_prob_this ? 1 : 0
        Y = population_init[i]
        if a == 1
            N1 += 1
            update_state!(s1, Y)
        else
            N2 += 1
            update_state!(s2, Y)
        end
        Y_out[i] = Y
        a_out[i] = a

        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)
        ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)
        if decreasing
            ap_logodds = -ap_logodds
        end
        allocation_prob_this = _logistic(ap_logodds)
    end
end


@everywhere function _randomization_test_one_arm(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    n_randomizations::Int, alpha_level::Float64,
    tpp::Int, decreasing::Bool,
    rng::AbstractRNG,
)
    Y_obs = Vector{Float64}(undef, Tsize)
    a_obs = Vector{Int}(undef, Tsize)
    N1 = _ts_trial_unkv!(
        Y_obs, a_obs;
        Tsize=Tsize, true_mu_1=true_mu_1, true_mu_2=true_mu_2, true_sigma=true_sigma,
        par_1=par_1, par_2=par_2, tp=tp, N_init=N_init,
        tpp=tpp, decreasing=decreasing, rng=rng,
    )

    y1_obs, y2_obs = _split_by_a(Y_obs, a_obs)
    t_obs = _tstat_welch(y1_obs, y2_obs)

    Y_buf = Vector{Float64}(undef, Tsize)
    a_buf = Vector{Int}(undef, Tsize)
    null_t = Vector{Float64}(undef, n_randomizations)
    @inbounds for k in 1:n_randomizations
        _re_randomize!(
            Y_buf, a_buf;
            Tsize=Tsize, par_1=par_1, par_2=par_2, tp=tp, N_init=N_init,
            tpp=tpp, decreasing=decreasing,
            population_init=Y_obs, rng=rng,
        )
        y1_r, y2_r = _split_by_a(Y_buf, a_buf)
        null_t[k] = _tstat_welch(y1_r, y2_r)
    end

    # C = re-randomized statistics at least as extreme as the observed one
    # (ties count), p = (1 + C)/(B + 1) <= alpha  <=>  C <= c_max.
    C = decreasing ? count(<=(t_obs), null_t) : count(>=(t_obs), null_t)
    reject = C <= _randomization_test_c_max(alpha_level, n_randomizations) ? 1 : 0
    return reject, N1
end


@everywhere function single_trial_randomization_test_opt(
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    n_randomizations::Int, alpha_level::Float64,
    tpp::Int, decreasing::Bool,
    seed::Int,
)
    rng = StableRNG(seed)
    return _randomization_test_one_arm(;
        Tsize=Tsize,
        true_mu_1=true_mu_1, true_mu_2=true_mu_2, true_sigma=true_sigma,
        par_1=par_1, par_2=par_2,
        tp=tp, N_init=N_init,
        n_randomizations=n_randomizations, alpha_level=alpha_level,
        tpp=tpp, decreasing=decreasing, rng=rng,
    )
end


@everywhere function _run_trial_batch_randomization_test(
    seeds::AbstractVector{<:Integer},
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    n_randomizations::Int, alpha_level::Float64,
    tpp::Int, decreasing::Bool,
)
    nb   = length(seeds)
    res  = Vector{Int}(undef, nb)
    res1 = Vector{Int}(undef, nb)

    @inbounds for j in 1:nb
        r, n1 = single_trial_randomization_test_opt(
            Tsize, true_mu_1, true_mu_2, true_sigma,
            par_1, par_2, tp, N_init,
            n_randomizations, alpha_level,
            tpp, decreasing,
            seeds[j],
        )
        res[j]  = r
        res1[j] = n1
    end

    return res, res1
end


################################################################################
# Prior matching (main process only)
################################################################################

struct NIGParams
    m::Float64
    V::Float64
    a::Float64
    b::Float64
end

function nig_posterior_match(n::Integer, mean_true::Real, var_true::Real)
    m = Float64(mean_true)
    V = Float64(n)
    a = max((n - 1) / 2.0, 0.5)
    b = var_true * a
    return NIGParams(m, V, a, b)
end


################################################################################
# Batch helper
################################################################################

function _make_batches(seeds::AbstractVector{<:Integer}, batch_size::Int)
    n       = length(seeds)
    batches = Vector{Vector{Int}}()
    i       = 1
    while i <= n
        j = min(i + batch_size - 1, n)
        push!(batches, collect(seeds[i:j]))
        i = j + 1
    end
    return batches
end
