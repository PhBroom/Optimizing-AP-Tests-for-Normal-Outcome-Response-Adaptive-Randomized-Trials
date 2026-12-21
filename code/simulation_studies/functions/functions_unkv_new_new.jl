using Distributed
using DataFrames
using Distributions
using Statistics
using QuadGK
using StatsBase
using HypothesisTests
using FastGaussQuadrature
using Random
using StableRNGs

# ── Random streams ───────────────────────────────────────────────────────────
# Every draw comes from its own StableRNG, keyed by (study, configuration,
# trial, purpose, sub-index) in disjoint bit fields and mixed with the master
# seed through the SplitMix64 bijection. Different keys therefore never share a
# seed, and results do not depend on the number of workers.
const PURPOSE_OBS_HA    = 1  # observed HA trial: p*, RT and Welch power, AP power
const PURPOSE_OBS_H0    = 2  # observed H0 trial: RT and Welch type I error, ENS_H0
const PURPOSE_RERAND_HA = 3  # re-randomization i of the HA trial (sub = i)
const PURPOSE_RERAND_H0 = 4  # re-randomization i of the H0 trial (sub = i)
const PURPOSE_AP_CAL    = 5  # AP calibration null trial (critical value)
const PURPOSE_AP_NULL   = 6  # independent AP null trial (type I error)
const PURPOSE_BOOT      = 7  # bootstrap of the AP MCSEs (trial = 0)

function _splitmix64(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

function stream_rng(seed::Integer, study_id::Integer, config_id::Integer,
                    trial_id::Integer, purpose::Integer, sub::Integer = 0)
    (0 <= seed && 0 <= study_id < 4 && 0 <= config_id < 4096 && 0 <= trial_id < 2^20 &&
     1 <= purpose < 16 && 0 <= sub < 2^14) || error("random stream key outside its bit fields")
    key = (UInt64(study_id) << 50) | (UInt64(config_id) << 38) | (UInt64(trial_id) << 18) |
          (UInt64(purpose) << 14) | UInt64(sub)
    return StableRNG(_splitmix64(_splitmix64(UInt64(seed)) ⊻ key))
end

# Dependency functions
function convert_gamma_to_chisq(gpar)
    return (
        mu = gpar.m,
        kappa = gpar.V,      # Should be V, not 1/V
        nu = 2 * gpar.a,
        sigsq = gpar.b / gpar.a
    )
end

function block_randomization(N::Int, rng::AbstractRNG = Random.default_rng())
    # Ensure N is even for equal allocation to 2 groups
    if N % 2 != 0
        error("N must be even for equal block randomization into 2 groups.")
    end

    # Create blocks of assignments
    block = [0, 1]
    num_blocks = div(N, 2)

    # Repeat and shuffle blocks
    assignments = vcat([block for _ in 1:num_blocks]...)
    shuffle!(rng, assignments)

    return assignments
end

function update_par_nichisq(y, par)
    oldpar = par
    n = length(y)
    ybar = mean(y)
    yss = sum((y .- ybar).^2)
    new_par = (
        mu = (oldpar.mu * oldpar.kappa + n * ybar) / (oldpar.kappa + n),
        kappa = oldpar.kappa + n,
        nu = oldpar.nu + n,
        sigsq = (1 / (oldpar.nu + n)) * (oldpar.nu * oldpar.sigsq + yss + ((n * oldpar.kappa) / (n + oldpar.kappa)) * (ybar - oldpar.mu)^2)
    )

    return new_par
end

function get_df_and_critical_value(test_df::DataFrame, alpha::Float64, decreasing::Bool)
    Y_a1 = test_df[test_df.a .== 1, :Y]
    Y_a0 = test_df[test_df.a .== 0, :Y]

    n1 = length(Y_a1)
    n0 = length(Y_a0)
    v1 = var(Y_a1, corrected=true)
    v0 = var(Y_a0, corrected=true)

    num = (v0/n0 + v1/n1)^2
    denom = ((v1/n1)^2)/(n1-1) + ((v0/n0)^2)/(n0-1)
    df = num / denom

    t_dist = TDist(df)
    if decreasing == true
        critical_value = quantile(t_dist, alpha)
    else
        critical_value = quantile(t_dist, 1 - alpha)
    end
    return df, critical_value
end

function t_test(test_df, critical_value, decreasing::Bool)
    Y_a1 = test_df[test_df.a .== 1, :Y]
    Y_a0 = test_df[test_df.a .== 0, :Y]

    # Welch t statistic (separate variances), matching the Welch-Satterthwaite
    # df of get_df_and_critical_value, one-sided, reject at p <= alpha.
    t_stat = _tstat_welch(Y_a1, Y_a0)

    if decreasing == true
        reject = t_stat <= critical_value ? 1 : 0
    else
        reject = t_stat >= critical_value ? 1 : 0
    end
end

# FixedPopulation: a fixed outcome sequence
@everywhere mutable struct FixedPopulation
    sequence::Vector{Float64}
    current_index::Int
end

# Constructor
@everywhere function FixedPopulation(sequence::Vector{Float64})
    FixedPopulation(copy(sequence), 1)
end

# Reset for rerandomization
@everywhere function reset!(pop::FixedPopulation)
    pop.current_index = 1
    return pop
end

# draw_sample!: draws from the fixed sequence
@everywhere function draw_sample!(population_arm::FixedPopulation)
    if population_arm.current_index > length(population_arm.sequence)
        return missing, population_arm
    end

    sample = population_arm.sequence[population_arm.current_index]
    population_arm.current_index += 1

    return sample, population_arm
end

struct NIGParams
    m::Real      # mean location
    V::Real      # precision/sample size for mean
    a::Real      # shape parameter for inverse-gamma
    b::Real      # scale parameter for inverse-gamma
end

function nig_posterior_match(n::Integer, mean_true::Real, var_true::Real)
    m = mean_true
    V = n
    a = (n - 1) / 2
    b = var_true * a  # = var_true * (n - 1) / 2
    return NIGParams(m, V, a, b)
end

# ============================================================================
# Welch-Satterthwaite approximation of P(mu1 > mu2)
# ============================================================================
# Instead of integrating a t-CDF times a t-PDF numerically, D = mu1 - mu2 is
# approximated by a single t distribution with Welch-Satterthwaite degrees of
# freedom, so P(mu1 > mu2) = P(D > 0) = F_{t_nu}(t) with t as below. Exact as
# nu -> Inf. Accuracy and runtime against Gauss-Legendre quadrature: supplement,
# tab:gl-vs-ws.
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

# Tempered log-odds: logit(pi^c) = c * logit(pi), with exponent c * i / (2T) in
# the tpp variant. The allocation probability is its logistic, so no clamp is
# needed.
@everywhere @inline function _temper_logodds(
    lo::Float64, tp::Float64, tpp::Int, i_for_tpp::Int, Tsize::Int
)
    return tpp == 0 ? tp * lo : tp * (i_for_tpp / (2.0 * Tsize)) * lo
end

@everywhere @inline _logistic(z::Float64) = 1.0 / (1.0 + exp(-z))

# ============================================================================
# Welford state for incremental posterior updates (O(1) per step instead of
# O(n) for repeated update_par_nichisq).
# ============================================================================
@everywhere mutable struct PostState
    n::Int
    mean::Float64
    M2::Float64
end

@everywhere PostState() = PostState(0, 0.0, 0.0)

# Incremental update (Welford, numerically stable).
@everywhere @inline function update_state!(s::PostState, y::Float64)
    s.n += 1
    delta = y - s.mean
    s.mean += delta / s.n
    s.M2 += delta * (y - s.mean)
    return s
end

# Posterior parameters (mu, kappa, nu, sigsq) from prior + Welford state.
# Equivalent to update_par_nichisq(y, prior) for the n observed values y with
# running mean and M2 = sum((y - mean)^2).
@everywhere @inline function _posterior_from_state(prior, s::PostState)
    n = s.n
    n == 0 && return prior
    ybar = s.mean
    yss = s.M2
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

# Single-pass split into y1 (a==1) and y2 (a==0) without Boolean-mask
# allocation. Computed once per trial evaluation rather than per statistic call.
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


@everywhere function TS_trial_simulate_df_unkv(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int = 0,
    decreasing::Bool = true,
    rng::AbstractRNG = Random.default_rng()
)
    result_size = Tsize

    N1_vals = zeros(Int, result_size)
    N2_vals = zeros(Int, result_size)
    mu01_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    kappa01_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    nu01_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    sigsq01_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    mu02_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    kappa02_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    nu02_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    sigsq02_vals = Vector{Union{Missing, Float64}}(missing, result_size)
    allocation_prob_vals = zeros(Float64, result_size)
    # log-odds of allocation_prob_vals, 0 (probability 0.5) before row N_init
    ap_logodds_vals = zeros(Float64, result_size)
    Y_vals = zeros(Float64, result_size)
    a_vals = zeros(Int, result_size)

    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    # Welford states replace repeated update_par_nichisq(obs_group_*_Y, .)
    s1 = PostState()
    s2 = PostState()

    N1, N2 = 0, 0
    assignments = block_randomization(N_init, rng)

    for (i, a) in enumerate(assignments)
        if a == 1
            N1 += 1
            Y = rand(rng, Normal(true_mu_1, true_sigma))
            update_state!(s1, Y)
        else
            N2 += 1
            Y = rand(rng, Normal(true_mu_2, true_sigma))
            update_state!(s2, Y)
        end

        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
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
    # Row N_init holds the posterior after the initial block and the next
    # allocation probability, like the rows after it. With N_init = T this is
    # the AP statistic from the posterior after all T outcomes.
    mu01_vals[N_init] = upd_1_x.mu
    kappa01_vals[N_init] = upd_1_x.kappa
    nu01_vals[N_init] = upd_1_x.nu
    sigsq01_vals[N_init] = upd_1_x.sigsq
    mu02_vals[N_init] = upd_2_x.mu
    kappa02_vals[N_init] = upd_2_x.kappa
    nu02_vals[N_init] = upd_2_x.nu
    sigsq02_vals[N_init] = upd_2_x.sigsq
    allocation_prob_vals[N_init] = allocation_prob_this
    ap_logodds_vals[N_init] = ap_logodds

    for i in (N_init + 1):result_size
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

        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)

        ap_logodds_next = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)
        if decreasing
            ap_logodds_next = -ap_logodds_next
        end
        allocation_prob_next = _logistic(ap_logodds_next)

        N1_vals[i] = N1
        N2_vals[i] = N2
        mu01_vals[i] = upd_1_x.mu
        kappa01_vals[i] = upd_1_x.kappa
        nu01_vals[i] = upd_1_x.nu
        sigsq01_vals[i] = upd_1_x.sigsq
        mu02_vals[i] = upd_2_x.mu
        kappa02_vals[i] = upd_2_x.kappa
        nu02_vals[i] = upd_2_x.nu
        sigsq02_vals[i] = upd_2_x.sigsq
        allocation_prob_vals[i] = allocation_prob_next
        ap_logodds_vals[i] = ap_logodds_next
        Y_vals[i] = Y
        a_vals[i] = a

        allocation_prob_this = allocation_prob_next
    end

    DataFrame(
        N1 = N1_vals,
        N2 = N2_vals,
        mu01 = mu01_vals,
        kappa01 = kappa01_vals,
        nu01 = nu01_vals,
        sigsq01 = sigsq01_vals,
        mu02 = mu02_vals,
        kappa02 = kappa02_vals,
        nu02 = nu02_vals,
        sigsq02 = sigsq02_vals,
        allocation_prob_this = allocation_prob_vals,
        ap_logodds = ap_logodds_vals,
        Y = Y_vals,
        a = a_vals
    )
end


# run_randomization_unkv_2: rerandomization on the FixedPopulation, with a
# Welford state and a NamedTuple (a, Y) instead of a 13-column DataFrame. The
# caller (run_single_trial_all_tests_unkv_faster_2) uses only .a and .Y.
@everywhere function run_randomization_unkv_2(
    Tsize::Int,
    true_sigma::Float64,
    par_1::NamedTuple,
    par_2::NamedTuple,
    N_init::Int,
    tp::Float64,
    population_init::Vector{Float64};
    decreasing::Bool = false,
    tpp::Int = 0,
    rng::AbstractRNG = Random.default_rng()
)
    # a FixedPopulation, not a plain copy
    population_y = FixedPopulation(population_init)

    result_size = Tsize

    Y_vals = zeros(Float64, result_size)
    a_vals = zeros(Int, result_size)

    # Convert parameters only once
    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    # Welford states replace repeated update_par_nichisq(obs_group_*_Y, .)
    s1 = PostState()
    s2 = PostState()

    # Initialize counters and parameters
    N1, N2 = 0, 0
    assignments = block_randomization(N_init, rng)

    for (i, a) in enumerate(assignments)
        # Draw from the fixed sequence
        Y, population_y = draw_sample!(population_y)

        if a == 1
            N1 += 1
            update_state!(s1, Y)
        else
            N2 += 1
            update_state!(s2, Y)
        end

        Y_vals[i] = Y
        a_vals[i] = a
    end

    upd_1_x = _posterior_from_state(par_1_x, s1)
    upd_2_x = _posterior_from_state(par_2_x, s2)

    ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, N_init, Tsize)
    if decreasing == true
        ap_logodds = -ap_logodds
    end
    allocation_prob_this = _logistic(ap_logodds)

    for i in (N_init + 1):result_size
        # Generate assignment based on current probability
        a = rand(rng) < allocation_prob_this ? 1 : 0

        # Draw the NEXT outcome from the fixed sequence
        Y, population_y = draw_sample!(population_y)

        # Process assignment and update values
        if a == 1
            N1 += 1
            update_state!(s1, Y)
        else
            N2 += 1
            update_state!(s2, Y)
        end

        # Update parameters via the Welford state
        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)
        ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)

        Y_vals[i] = Y
        a_vals[i] = a

        # flip after tempering
        if decreasing == true
            ap_logodds = -ap_logodds
        end
        allocation_prob_this = _logistic(ap_logodds)
    end

    return (a = a_vals, Y = Y_vals)
end




@everywhere function run_single_trial_all_tests_unkv_faster_2(
    n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma, par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing;
    seed::Integer, study_id::Integer, config_id::Integer, trial_id::Integer
)
    # Run single trials

    trial_data_HA = TS_trial_simulate_df_unkv(
        Tsize = Tsize,
        true_mu_1 = true_mu_1,
        true_mu_2 = true_mu_0,
        true_sigma = true_sigma,
        par_1 = par_1,
        par_2 = par_2,
        tp = tp,
        N_init = N_init,
        run_in = run_in,
        tpp = tpp,
        decreasing = decreasing,
        rng = stream_rng(seed, study_id, config_id, trial_id, PURPOSE_OBS_HA)
    )
    trial_data_H0 = TS_trial_simulate_df_unkv(
        Tsize = Tsize,
        true_mu_1 = true_mu_0,
        true_mu_2 = true_mu_0,
        true_sigma = true_sigma,
        par_1 = par_1,
        par_2 = par_2,
        tp = tp,
        N_init = N_init,
        run_in = run_in,
        tpp = tpp,
        decreasing = decreasing,
        rng = stream_rng(seed, study_id, config_id, trial_id, PURPOSE_OBS_H0)
    )

    # Randomization Test for HA (Welch t statistic, split once in advance).
    # Early stop: C only grows, so once C > c_max no rejection is possible and
    # once C + (draws left) <= c_max rejection is certain. The decision equals
    # the one after all B draws, and every re-randomization has its own keyed
    # stream, so skipped draws shift nothing else.
    c_max = _randomization_test_c_max(alpha_level, n_randomizations)
    y_values_HA = trial_data_HA.Y
    y1_HA, y2_HA = _split_by_a(y_values_HA, trial_data_HA.a)
    original_t_HA = _tstat_welch(y1_HA, y2_HA)

    C = 0
    @inbounds for i in 1:n_randomizations
        (C > c_max || C + (n_randomizations - i + 1) <= c_max) && break
        random_data = run_randomization_unkv_2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA; decreasing = decreasing, tpp = tpp,
                                               rng = stream_rng(seed, study_id, config_id, trial_id, PURPOSE_RERAND_HA, i))
        y1_r, y2_r = _split_by_a(random_data.Y, random_data.a)
        t_r = _tstat_welch(y1_r, y2_r)
        C += decreasing ? (t_r <= original_t_HA) : (t_r >= original_t_HA)
    end
    res_pwr_rand_t = C <= c_max ? 1 : 0


    # Randomization Test for H0
    y_values_H0 = trial_data_H0.Y
    y1_H0, y2_H0 = _split_by_a(y_values_H0, trial_data_H0.a)
    original_t_H0 = _tstat_welch(y1_H0, y2_H0)

    C = 0
    @inbounds for i in 1:n_randomizations
        (C > c_max || C + (n_randomizations - i + 1) <= c_max) && break
        random_data = run_randomization_unkv_2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0; decreasing = decreasing, tpp = tpp,
                                               rng = stream_rng(seed, study_id, config_id, trial_id, PURPOSE_RERAND_H0, i))
        y1_r, y2_r = _split_by_a(random_data.Y, random_data.a)
        t_r = _tstat_welch(y1_r, y2_r)
        C += decreasing ? (t_r <= original_t_H0) : (t_r >= original_t_H0)
    end
    res_alpha_rand_t = C <= c_max ? 1 : 0


    # T-test
    test_df_H0 = DataFrame(trial_data_H0)
    df_H0, crit_H0 = get_df_and_critical_value(test_df_H0, alpha_level, decreasing)
    res_alpha_ttest = t_test(test_df_H0, crit_H0, decreasing)


    test_df_HA = DataFrame(trial_data_HA)
    df_HA, crit_HA = get_df_and_critical_value(test_df_HA, alpha_level, decreasing)
    res_pwr_ttest = t_test(test_df_HA, crit_HA, decreasing)

    # Allocation Test: AP_T^next on the log-odds scale, from the posterior after
    # all T outcomes (run_in does not enter this statistic).
    allocation_prob_H0 = trial_data_H0.ap_logodds[end]
    allocation_prob_HA = trial_data_HA.ap_logodds[end]
    ens_H0 = maximum(trial_data_H0.N1)
    ens_HA = maximum(trial_data_HA.N1)

    # AP calibration and independent null samples: separate H0 trials, so the
    # AP type I error is not evaluated on the sample that calibrates it.
    ap_null_trial(purpose) = TS_trial_simulate_df_unkv(
        Tsize = Tsize, true_mu_1 = true_mu_0, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1, par_2 = par_2, tp = tp, N_init = N_init, run_in = run_in,
        tpp = tpp, decreasing = decreasing,
        rng = stream_rng(seed, study_id, config_id, trial_id, purpose)
    ).ap_logodds[end]
    allocation_prob_cal  = ap_null_trial(PURPOSE_AP_CAL)
    allocation_prob_null = ap_null_trial(PURPOSE_AP_NULL)


    return (
        ens_H0, ens_HA, res_pwr_rand_t, res_alpha_rand_t,
        res_pwr_ttest, res_alpha_ttest,
        allocation_prob_H0, allocation_prob_HA,
        allocation_prob_cal, allocation_prob_null
    )
end


@everywhere function run_multiple_trials_all_tests_dist_faster_2(;
    n_trials::Int,
    n_randomizations::Int,
    Tsize,
    true_mu_1,
    true_mu_0,
    true_sigma,
    par_1,
    par_2,
    N_init,
    tp,
    alpha_level,
    run_in,
    tpp,
    decreasing,
    seed::Int,
    study_id::Int,
    config_id::Int
)
    # Every trial draws from its own keyed streams (stream_rng), so the result
    # does not depend on which worker runs it.
    results = pmap(1:n_trials) do trial_id
        run_single_trial_all_tests_unkv_faster_2(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing;
            seed = seed, study_id = study_id, config_id = config_id, trial_id = trial_id
        )
    end

    # Unpack results
    res_ens_H0         = [r[1]  for r in results]
    res_ens_HA         = [r[2]  for r in results]
    res_pwr_rand_t     = [r[3]  for r in results]
    res_alpha_rand_t   = [r[4]  for r in results]
    res_pwr_ttest      = [r[5]  for r in results]
    res_alpha_ttest    = [r[6] for r in results]
    allocation_prob_HA = [r[8] for r in results]
    allocation_prob_cal  = [r[9]  for r in results]
    allocation_prob_null = [r[10] for r in results]

    # Summary stats
    res_ens_H0    = mean(res_ens_H0)
    res_ens_HA    = mean(res_ens_HA)
    pwr_rand_t    = mean(res_pwr_rand_t)
    alpha_rand_t  = mean(res_alpha_rand_t)
    pwr_ttest     = mean(res_pwr_ttest)
    alpha_ttest   = mean(res_alpha_ttest)

    # AP: critical value from the calibration sample, type I error on the
    # independent null sample, power on the observed HA trials.
    allo_critical_value = quantile(allocation_prob_cal, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_null) / n_trials

    return res_ens_H0,
           res_ens_HA,
           pwr_rand_t,
           alpha_rand_t,
           pwr_ttest,
           alpha_ttest,
           pwr_allo_test,
           alpha_allo_test
end


@everywhere function run_multiple_trials_all_tests_dist_faster_2_with_mcse(;
    n_trials::Int,
    n_randomizations::Int,
    Tsize,
    true_mu_1,
    true_mu_0,
    true_sigma,
    par_1,
    par_2,
    N_init,
    tp,
    alpha_level,
    run_in,
    tpp,
    decreasing,
    seed::Int,
    study_id::Int,
    config_id::Int,
    n_boot::Int=2000
)
    # Every trial draws from its own keyed streams (stream_rng), so the result
    # does not depend on which worker runs it.
    results = pmap(1:n_trials) do trial_id
        run_single_trial_all_tests_unkv_faster_2(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing;
            seed = seed, study_id = study_id, config_id = config_id, trial_id = trial_id
        )
    end

    # Unpack
    res_ens_H0         = [r[1] for r in results]
    res_ens_HA         = [r[2] for r in results]
    res_pwr_rand_t     = [r[3] for r in results]
    res_alpha_rand_t   = [r[4] for r in results]
    res_pwr_ttest      = [r[5] for r in results]
    res_alpha_ttest    = [r[6] for r in results]
    allocation_prob_HA = [r[8] for r in results]
    allocation_prob_cal  = [r[9]  for r in results]
    allocation_prob_null = [r[10] for r in results]

    # Point estimates
    ens_H0_mean   = mean(res_ens_H0)
    ens_HA_mean   = mean(res_ens_HA)
    pwr_rand_t    = mean(res_pwr_rand_t)
    alpha_rand_t  = mean(res_alpha_rand_t)
    pwr_ttest     = mean(res_pwr_ttest)
    alpha_ttest   = mean(res_alpha_ttest)

    # AP: critical value from the calibration sample, type I error on the
    # independent null sample, power on the observed HA trials.
    allo_critical_value = quantile(allocation_prob_cal, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_null) / n_trials

    # ── MC-SEs ──

    # 1) Randomization test: binomial SE
    mcse_pwr_rand   = sqrt(pwr_rand_t   * (1 - pwr_rand_t)   / n_trials)
    mcse_alpha_rand = sqrt(alpha_rand_t  * (1 - alpha_rand_t) / n_trials)

    # 2) t-test: binomial SE
    mcse_pwr_tt     = sqrt(pwr_ttest  * (1 - pwr_ttest)  / n_trials)
    mcse_alpha_tt   = sqrt(alpha_ttest * (1 - alpha_ttest) / n_trials)

    # 3) AP test: bootstrap MCSE, resampling calibration, HA and independent
    #    null samples separately, so it includes the calibration uncertainty.
    rng_boot = stream_rng(seed, study_id, config_id, 0, PURPOSE_BOOT)
    boot_powers = Vector{Float64}(undef, n_boot)
    boot_alphas = Vector{Float64}(undef, n_boot)
    for b in 1:n_boot
        cal_boot  = allocation_prob_cal[rand(rng_boot, 1:n_trials, n_trials)]
        ha_boot   = allocation_prob_HA[rand(rng_boot, 1:n_trials, n_trials)]
        null_boot = allocation_prob_null[rand(rng_boot, 1:n_trials, n_trials)]
        c_boot  = quantile(cal_boot, 1 - alpha_level)
        boot_powers[b] = count(x -> x > c_boot, ha_boot) / n_trials
        boot_alphas[b] = count(x -> x > c_boot, null_boot) / n_trials
    end
    mcse_pwr_allo   = std(boot_powers)
    mcse_alpha_allo = std(boot_alphas)

    return ens_H0_mean, ens_HA_mean,
           pwr_rand_t, alpha_rand_t,
           pwr_ttest, alpha_ttest,
           pwr_allo_test, alpha_allo_test,
           mcse_pwr_rand, mcse_alpha_rand,
           mcse_pwr_tt, mcse_alpha_tt,
           mcse_pwr_allo, mcse_alpha_allo
end

