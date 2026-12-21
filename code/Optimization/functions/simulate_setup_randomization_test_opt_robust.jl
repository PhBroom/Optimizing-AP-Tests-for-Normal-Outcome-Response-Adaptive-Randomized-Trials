################################################################################
# simulate_setup_randomization_test_opt_robust.jl
# Randomization-test (RT) backend of the design search.
#
# Parallel to simulate_setup_ap_opt_robust.jl, with two differences:
#   1. Each trial returns the RT decision in {0, 1}, so there is no critical
#      value across trials.
#   2. Aggregation over scenarios: min_power and max_alpha. There is no
#      crit_method, which would change the test.
#
# Scenarios: null centre u = 0 and u = ±k for each k in ks (production: ks = [k]).
################################################################################

# --- Shared helpers, formerly in simulate_setup_rt_opt.jl ---

using Distributed
using Distributions, Random, Statistics
using StableRNGs

if nprocs() == 1
    n_workers = parse(Int, get(ENV, "JULIA_NUM_WORKERS", "25"))
    addprocs(n_workers)
end

@everywhere using Distributions, Random, Statistics
@everywhere using StableRNGs


################################################################################
# Helpers needed on all workers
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

@everywhere function _split_by_a(y::AbstractVector{<:Real}, a::AbstractVector{<:Integer})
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
# NIG prior matching (main process only)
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
# TS trial without a DataFrame, same mathematics as TS_trial_simulate_df_unkv
# (simulation_studies/functions/functions_unkv_new_new.jl). Writes Y_vals and
# a_vals into preallocated vectors and returns N1.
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


################################################################################
# Rerandomization with a fixed outcome sequence, same mathematics as
# run_randomization_unkv_2 (functions_unkv_new_new.jl). Outcomes are taken from
# population_init, the allocation is rerandomized, posterior update and
# tempering are as in the TS trial.
################################################################################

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


################################################################################
# One trial: RT decision in {0, 1} and N1. Same as the randomization-test path
# of run_single_trial_all_tests_unkv_faster_2 (functions_unkv_new_new.jl), with
# the Welch t statistic. The t-test and the AP test are not computed here.
################################################################################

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

    # C = re-randomized statistics at least as extreme as the observed one
    # (ties count), p = (1 + C)/(B + 1) <= alpha  <=>  C <= c_max.
    # Early stop: C only grows, so once C > c_max no rejection is possible,
    # and once C + (draws left) <= c_max rejection is certain. The decision
    # equals the one after all B draws. The trial RNG is not used after this
    # function returns (single_trial_randomization_test_opt seeds a fresh one).
    c_max = _randomization_test_c_max(alpha_level, n_randomizations)
    Y_buf = Vector{Float64}(undef, Tsize)
    a_buf = Vector{Int}(undef, Tsize)
    C = 0
    @inbounds for k in 1:n_randomizations
        (C > c_max || C + (n_randomizations - k + 1) <= c_max) && break
        _re_randomize!(
            Y_buf, a_buf;
            Tsize=Tsize, par_1=par_1, par_2=par_2, tp=tp, N_init=N_init,
            tpp=tpp, decreasing=decreasing,
            population_init=Y_obs, rng=rng,
        )
        y1_r, y2_r = _split_by_a(Y_buf, a_buf)
        t_r = _tstat_welch(y1_r, y2_r)
        C += decreasing ? (t_r <= t_obs) : (t_r >= t_obs)
    end
    reject = C <= c_max ? 1 : 0
    return reject, N1
end


################################################################################
# Single trial with explicit seed, as single_trial_ap_opt.
################################################################################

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


################################################################################
# Batches of trials per worker (less pmap overhead).
################################################################################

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


################################################################################
# Worker function: paired bootstrap of the H0 and HA decisions (same indices).
# Returns (boot_min_powers, boot_max_alphas), each of length n_iter.
################################################################################

@everywhere function _boot_chunk_randomization_test(
    n_iter::Int,
    seed_base::Int,
    h0_data::Vector{Vector{Int}},
    ha_data::Vector{Vector{Int}},
    num_trials::Int,
    power_method::String = "min",
    alpha_method::String = "max",
)
    n_scen = length(h0_data)
    rng_b  = MersenneTwister(seed_base)
    out_pwr   = Vector{Float64}(undef, n_iter)
    out_alpha = Vector{Float64}(undef, n_iter)
    powers = Vector{Float64}(undef, n_scen)
    alphas = Vector{Float64}(undef, n_scen)

    @inbounds for j in 1:n_iter
        for i in 1:n_scen
            idx = rand(rng_b, 1:num_trials, num_trials)
            ha_vec = ha_data[i]
            h0_vec = h0_data[i]
            cnt_ha = 0
            cnt_h0 = 0
            for k in 1:num_trials
                cnt_ha += ha_vec[idx[k]]
                cnt_h0 += h0_vec[idx[k]]
            end
            powers[i] = cnt_ha / num_trials
            alphas[i] = cnt_h0 / num_trials
        end
        out_pwr[j]   = power_method == "mean" ? mean(powers) : minimum(powers)
        out_alpha[j] = alpha_method == "mean" ? mean(alphas) : maximum(alphas)
    end
    return out_pwr, out_alpha
end


################################################################################
# Trial phase over all scenarios, one RT decision per trial.
################################################################################

function _simulate_robust_core(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    power_method::String = "min",
    alpha_method::String = "max",
    Tsize::Int = 140,
    run_in::Int = 140,
    n_randomizations::Int = 1000,
    num_trials::Int = 5000,
    include_h0::Bool = true,
)
    mu_prior_tuned        = Float64(params[1])
    N_init_raw            = Float64(params[2])
    tp                    = Float64(params[3])
    treatment_prior_shift = Float64(treatment_prior_shift)

    m_prior_init = 0.0
    true_gap     = 0.5
    true_sigma   = 0.9
    alpha_level  = 0.025
    run_in       = clamp(run_in, 1, Tsize)   # unused by the RT, kept for a uniform signature
    tpp          = 0
    decreasing   = true

    N_init = 2 * round(Int, N_init_raw / 2)

    true_mu  = 0.0
    true_var = true_sigma^2

    p_nig_1       = nig_posterior_match(prior_ess_1, true_mu, true_var)
    V01, a01, b01 = p_nig_1.V, p_nig_1.a, p_nig_1.b
    par_1 = (V = V01, a = a01,
             m = mu_prior_tuned + treatment_prior_shift, b = b01)

    p_nig_2       = nig_posterior_match(prior_ess_2, true_mu, true_var)
    V02, a02, b02 = p_nig_2.V, p_nig_2.a, p_nig_2.b
    par_2 = (V = V02, a = a02, m = mu_prior_tuned, b = b02)

    ks_local = Float64[Float64(k) for k in ks]
    centers  = Float64[m_prior_init]
    for k in ks_local
        push!(centers, m_prior_init - k * sqrt(true_var))
        push!(centers, m_prior_init + k * sqrt(true_var))
    end
    n_scen = length(centers)
    # Seed bands inside an evaluation block (< 1e9): H0 at 1e7 + i*1e6 + t,
    # HA at 2e7 + i*1e6 + t.
    @assert num_trials < 1_000_000 && n_scen <= 9 "seed bands need num_trials < 1e6 and at most 9 scenarios"

    nw = max(1, nworkers())
    bs = clamp(ceil(Int, num_trials / (4 * nw)), 1, 2000)

    # include_h0 = false (RT search): only the HA trials are simulated. Their
    # seeds and scenario ids are those of the full run, the alphas are NaN.
    tasks = Tuple{Int, Vector{Int}, Float64, Float64}[]
    for (i, c) in enumerate(centers)
        h0_seeds = collect((seed + i * 1_000_000 + 10_000_000) .+ (1:num_trials))
        ha_seeds = collect((seed + i * 1_000_000 + 20_000_000) .+ (1:num_trials))
        if include_h0
            for batch in _make_batches(h0_seeds, bs)
                push!(tasks, (2i - 1, batch, c,            c))
            end
        end
        for batch in _make_batches(ha_seeds, bs)
            push!(tasks, (2i,     batch, c - true_gap,  c))
        end
    end

    all_results = pmap(tasks) do (sid, batch_seeds, mu1, mu2)
        r, n1 = _run_trial_batch_randomization_test(
            batch_seeds, Tsize, mu1, mu2, true_sigma,
            par_1, par_2, tp, N_init,
            n_randomizations, alpha_level,
            tpp, decreasing,
        )
        (sid, r, n1)
    end

    n_sids        = 2 * n_scen
    reject_by_sid = Dict(i => Int[] for i in 1:n_sids)
    n1_by_sid     = Dict(i => Int[] for i in 1:n_sids)
    for (sid, r, n1) in all_results
        append!(reject_by_sid[sid], r)
        append!(n1_by_sid[sid],     n1)
    end

    powers   = Vector{Float64}(undef, n_scen)
    alphas   = Vector{Float64}(undef, n_scen)
    ens_vals = Vector{Float64}(undef, n_scen)
    for i in 1:n_scen
        alphas[i]   = include_h0 ? mean(reject_by_sid[2i - 1]) : NaN
        powers[i]   = mean(reject_by_sid[2i])
        ens_vals[i] = mean(n1_by_sid[2i])
    end
    min_power = power_method == "mean" ? mean(powers) : minimum(powers)
    max_alpha = alpha_method == "mean" ? mean(alphas) : maximum(alphas)
    avg_ens   = mean(ens_vals)

    return avg_ens, min_power, max_alpha,
           reject_by_sid, n_scen, alpha_level, num_trials,
           powers, alphas, centers, ens_vals
end


################################################################################
# Search evaluation: (avg_ens, min_power, max_alpha).
################################################################################

function simulate_stats_robust_randomization_test(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    power_method::String = "min",
    alpha_method::String = "max",
    Tsize::Int = 140,
    run_in::Int = 140,
    n_randomizations::Int = 1000,
    num_trials::Int = 5000,
    include_h0::Bool = true,
)
    avg_ens, min_power, max_alpha, _, _, _, _, _, _, _, _ = _simulate_robust_core(
        params; seed = seed,
        ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        power_method = power_method,
        alpha_method = alpha_method,
        Tsize = Tsize,
        run_in = run_in,
        n_randomizations = n_randomizations,
        num_trials = num_trials,
        include_h0 = include_h0,
    )
    return avg_ens, min_power, max_alpha
end


################################################################################
# Evaluation with paired-bootstrap MCSE (not called by the drivers).
################################################################################

function simulate_stats_robust_randomization_test_with_mcse(
    params;
    seed::Int = 1,
    n_boot::Int = 2000,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    power_method::String = "min",
    alpha_method::String = "max",
    Tsize::Int = 140,
    run_in::Int = 140,
    n_randomizations::Int = 1000,
    num_trials::Int = 5000,
)
    avg_ens, min_power, max_alpha, reject_by_sid, n_scen, _, _, _, _, _, _ = _simulate_robust_core(
        params; seed = seed,
        ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        power_method = power_method,
        alpha_method = alpha_method,
        Tsize = Tsize,
        run_in = run_in,
        n_randomizations = n_randomizations,
        num_trials = num_trials,
    )

    h0_data = [reject_by_sid[2i - 1] for i in 1:n_scen]
    ha_data = [reject_by_sid[2i]     for i in 1:n_scen]

    nw_boot = max(1, nworkers())
    base    = n_boot ÷ nw_boot
    rest    = n_boot - base * nw_boot
    chunks  = [base + (w <= rest ? 1 : 0) for w in 1:nw_boot]
    chunks  = filter(>(0), chunks)

    boot_results = pmap(enumerate(chunks)) do (w, n_iter)
        _boot_chunk_randomization_test(
            n_iter,
            seed + 99_000_000 + w * 1_000_000,
            h0_data, ha_data, num_trials,
            power_method, alpha_method,
        )
    end

    boot_min_powers = reduce(vcat, [r[1] for r in boot_results])
    boot_max_alphas = reduce(vcat, [r[2] for r in boot_results])
    mcse_min_power  = std(boot_min_powers)
    mcse_max_alpha  = std(boot_max_alphas)

    return avg_ens, min_power, max_alpha, mcse_min_power, mcse_max_alpha
end


################################################################################
# Per-scenario powers, alphas and centres (verification and CSV output).
################################################################################

function compute_scenario_breakdown_randomization_test(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    power_method::String = "min",
    alpha_method::String = "max",
    Tsize::Int = 140,
    run_in::Int = 140,
    n_randomizations::Int = 1000,
    num_trials::Int = 5000,
)
    avg_ens, min_power, max_alpha, _, _, _, _, powers, alphas, centers, ens_vals =
        _simulate_robust_core(
            params; seed = seed,
            ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
            treatment_prior_shift = treatment_prior_shift,
            power_method = power_method,
            alpha_method = alpha_method,
            Tsize = Tsize,
            run_in = run_in,
            n_randomizations = n_randomizations,
            num_trials = num_trials,
        )
    return avg_ens, min_power, max_alpha, powers, alphas, centers, ens_vals
end
