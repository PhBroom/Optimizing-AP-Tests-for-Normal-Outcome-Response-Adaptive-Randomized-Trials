################################################################################
# KV (Known Variance) BRAR Simulation + Randomization Test (Simon & Simon style)
# - Rerandomization keeps the outcomes in the observed order and regenerates
#   the assignments sequentially under the adaptive rule.
# - `decreasing` flips the allocation rule and the one-sided tail.
################################################################################

using Distributed

# Make sure workers have packages (helps when you only include this file on master)
@everywhere begin
    using Random
    using DataFrames
    using Distributions
    using Statistics
    using StatsBase
    using HypothesisTests
end

################################################################################
# Utilities
################################################################################

@everywhere function block_randomization(N::Int)
    if N % 2 != 0
        error("N must be even for equal block randomization into 2 groups.")
    end
    block = [1, 0]
    assignments = vcat([block for _ in 1:div(N, 2)]...)
    shuffle!(assignments)
    return assignments
end

# (Not used by the rerandomization.)
@everywhere function draw_sample!(population_arm::Vector{Float64})
    if isempty(population_arm)
        return missing, population_arm
    end
    idx = rand(1:length(population_arm))
    sample = population_arm[idx]
    deleteat!(population_arm, idx)  # mutate in-place
    return sample, population_arm
end

################################################################################
# Welch critical value
################################################################################

@everywhere function get_df_and_critical_value(test_df::DataFrame, alpha::Float64; decreasing::Bool=false)
    Y_a1 = test_df[test_df.a .== 1, :Y]
    Y_a0 = test_df[test_df.a .== 0, :Y]

    n1 = length(Y_a1)
    n0 = length(Y_a0)
    v1 = var(Y_a1, corrected=true)
    v0 = var(Y_a0, corrected=true)

    num   = (v0/n0 + v1/n1)^2
    denom = ((v1/n1)^2)/(n1-1) + ((v0/n0)^2)/(n0-1)
    df = num / denom

    t_dist = TDist(df)
    critical_value = decreasing ? quantile(t_dist, alpha) : quantile(t_dist, 1 - alpha)
    return df, critical_value
end

@everywhere function t_test(test_df::DataFrame, critical_value; decreasing::Bool=false)
    Y_a1 = test_df[test_df.a .== 1, :Y]
    Y_a0 = test_df[test_df.a .== 0, :Y]

    n1 = length(Y_a1)
    n0 = length(Y_a0)
    mean1 = mean(Y_a1)
    mean0 = mean(Y_a0)
    var1 = var(Y_a1, corrected=true)
    var0 = var(Y_a0, corrected=true)

    sp = sqrt(((n1-1)*var1 + (n0-1)*var0) / (n1 + n0 - 2))
    t_stat = (mean1 - mean0) / (sp * sqrt(1/n1 + 1/n0))

    if decreasing
        return t_stat < critical_value ? 1 : 0
    else
        return t_stat > critical_value ? 1 : 0
    end
end

################################################################################
# KV posterior helpers + allocation rule
################################################################################

@everywhere @inline function post_mean_var_kv(n::Int, sumy::Float64,
                                             true_sigma::Float64,
                                             sigma_prior::Float64,
                                             mu_prior::Float64)
    denom = true_sigma^2 + n * sigma_prior^2
    mean_post = (true_sigma^2 * mu_prior + sigma_prior^2 * sumy) / denom
    var_post  = (sigma_prior^2 * true_sigma^2) / denom
    return mean_post, var_post
end

@everywhere @inline function pgreater_kv(n1::Int, s1::Float64, n0::Int, s0::Float64,
                                        true_sigma::Float64,
                                        sigma_prior::Float64,
                                        mu_prior::Float64)
    m1, v1 = post_mean_var_kv(n1, s1, true_sigma, sigma_prior, mu_prior)
    m0, v0 = post_mean_var_kv(n0, s0, true_sigma, sigma_prior, mu_prior)
    return cdf(Normal(0, 1), (m1 - m0) / max(sqrt(v1 + v0), eps()))
end

@everywhere @inline function temper_prob(p::Float64, tp::Float64)
    p = clamp(p, 1e-5, 1 - 1e-5)
    return (p^tp) / ((p^tp) + (1 - p)^tp)
end

@everywhere @inline function taper_then_temper(p::Float64, i::Int, Tsize::Int, tp::Float64)
    p = clamp(p, 1e-5, 1 - 1e-5)
    pow = i / (2 * Tsize)
    p_allo_1 = p^pow / (p^pow + (1 - p)^pow)
    p_allo_2 = (1 - p)^pow / ((1 - p)^pow + p^pow)
    return (p_allo_1^tp) / ((p_allo_1^tp) + (p_allo_2^tp))
end

@everywhere @inline function apply_tpp_and_direction(p_raw::Float64, i::Int, Tsize::Int,
                                                    tp::Float64, tpp::Int, decreasing::Bool)
    p = (tpp == 0) ? temper_prob(p_raw, tp) : taper_then_temper(p_raw, i, Tsize, tp)
    return decreasing ? (1 - p) : p
end

################################################################################
# 1) Actual trial simulation (KV)  -> returns NamedTuple of vectors
################################################################################

@everywhere function TS_trial_simulate_df_kv(
    Tsize::Int,
    true_mu_1::Float64, true_mu_0::Float64, true_sigma::Float64,
    sigma_prior::Float64, mu_prior::Float64,
    tp::Float64, N_init::Int;
    run_in::Int=1,
    tpp::Int=0,
    decreasing::Bool=false
)
    nrows = Tsize
    results = (
        N1 = zeros(Int, nrows),
        N2 = zeros(Int, nrows),
        mu_d_t = Vector{Union{Missing, Float64}}(missing, nrows),
        sigma_dt = Vector{Union{Missing, Float64}}(missing, nrows),
        allocation_prob = zeros(Float64, nrows),                             # prob used at i
        allocation_prob_next = Vector{Union{Missing, Float64}}(missing, nrows), # prob for i+1
        Y = zeros(Float64, nrows),
        y_mean_1 = zeros(Float64, nrows),
        y_mean_2 = zeros(Float64, nrows),
        a = zeros(Int, nrows)
    )

    N1 = 0; N0 = 0
    sum1 = 0.0; sum0 = 0.0

    # init block randomization
    assignments = block_randomization(N_init)
    for i in 1:min(N_init, nrows)
        a = assignments[i]
        if a == 1
            N1 += 1
            y = rand(Normal(true_mu_1, true_sigma))
            sum1 += y
        else
            N0 += 1
            y = rand(Normal(true_mu_0, true_sigma))
            sum0 += y
        end

        results.N1[i] = N1
        results.N2[i] = N0
        results.allocation_prob[i] = 0.5
        results.Y[i] = y
        results.a[i] = a
        results.y_mean_1[i] = (N1 == 0) ? 0.0 : sum1 / N1
        results.y_mean_2[i] = (N0 == 0) ? 0.0 : sum0 / N0
    end

    # prob for patient N_init+1
    p_raw = pgreater_kv(N1, sum1, N0, sum0, true_sigma, sigma_prior, mu_prior)
    p_this = apply_tpp_and_direction(p_raw, max(N_init, 1), Tsize, tp, tpp, decreasing)
    if N_init >= 1 && N_init <= nrows
        results.allocation_prob_next[N_init] = p_this
    end

    # main loop
    for i in (N_init+1):nrows
        a = rand() < p_this ? 1 : 0

        if a == 1
            N1 += 1
            y = rand(Normal(true_mu_1, true_sigma))
            sum1 += y
        else
            N0 += 1
            y = rand(Normal(true_mu_0, true_sigma))
            sum0 += y
        end

        m1, v1 = post_mean_var_kv(N1, sum1, true_sigma, sigma_prior, mu_prior)
        m0, v0 = post_mean_var_kv(N0, sum0, true_sigma, sigma_prior, mu_prior)
        mu_d = m1 - m0
        sd_d = sqrt(v1 + v0)

        p_raw_next = cdf(Normal(0, 1), mu_d / max(sd_d, eps()))
        p_next = apply_tpp_and_direction(p_raw_next, i, Tsize, tp, tpp, decreasing)

        results.N1[i] = N1
        results.N2[i] = N0
        results.mu_d_t[i] = mu_d
        results.sigma_dt[i] = sd_d
        results.allocation_prob[i] = p_this
        results.allocation_prob_next[i] = p_next
        results.Y[i] = y
        results.a[i] = a
        results.y_mean_1[i] = sum1 / N1
        results.y_mean_2[i] = sum0 / N0

        p_this = p_next
    end

    return results
end

################################################################################
# 2) Correct rerandomization for the Randomization Test:
#    - Fix y sequence (in observed ORDER), rerandomize assignments sequentially
################################################################################

@everywhere mutable struct FixedOutcomeStream
    y::Vector{Float64}
    idx::Int
end

@everywhere FixedOutcomeStream(y::Vector{Float64}) = FixedOutcomeStream(y, 1)

@everywhere @inline function next_y!(s::FixedOutcomeStream)
    y = s.y[s.idx]
    s.idx += 1
    return y
end

@everywhere function run_randomization_kv(
    Tsize::Int,
    true_sigma::Float64,
    sigma_prior::Float64,
    mu_prior::Float64,
    N_init::Int,
    tp::Float64,
    y_fixed::Vector{Float64};
    tpp::Int = 0,
    decreasing::Bool = false
)
    stream = FixedOutcomeStream(y_fixed)

    N1 = 0; N0 = 0
    sum1 = 0.0; sum0 = 0.0
    p_this = 0.5

    results = (
        N1 = zeros(Int, Tsize),
        N2 = zeros(Int, Tsize),
        mu_d_t = Vector{Union{Missing, Float64}}(missing, Tsize),
        sigma_dt = Vector{Union{Missing, Float64}}(missing, Tsize),
        allocation_prob = zeros(Float64, Tsize),
        allocation_prob_next = Vector{Union{Missing, Float64}}(missing, Tsize),
        Y = zeros(Float64, Tsize),
        y_mean_1 = zeros(Float64, Tsize),
        y_mean_2 = zeros(Float64, Tsize),
        a = zeros(Int, Tsize)
    )

    # init block randomization with fixed outcomes y_1..y_Ninit
    assignments = block_randomization(N_init)
    for i in 1:N_init
        a = assignments[i]
        y = next_y!(stream)

        if a == 1
            N1 += 1; sum1 += y
        else
            N0 += 1; sum0 += y
        end

        results.N1[i] = N1
        results.N2[i] = N0
        results.allocation_prob[i] = 0.5
        results.Y[i] = y
        results.a[i] = a
        results.y_mean_1[i] = (N1 == 0) ? 0.0 : sum1 / N1
        results.y_mean_2[i] = (N0 == 0) ? 0.0 : sum0 / N0
    end

    # prob for patient N_init+1
    p_raw = pgreater_kv(N1, sum1, N0, sum0, true_sigma, sigma_prior, mu_prior)
    p_this = apply_tpp_and_direction(p_raw, max(N_init, 1), Tsize, tp, tpp, decreasing)
    results.allocation_prob_next[N_init] = p_this

    for i in (N_init + 1):Tsize
        a = rand() < p_this ? 1 : 0
        y = next_y!(stream)

        if a == 1
            N1 += 1; sum1 += y
        else
            N0 += 1; sum0 += y
        end

        m1, v1 = post_mean_var_kv(N1, sum1, true_sigma, sigma_prior, mu_prior)
        m0, v0 = post_mean_var_kv(N0, sum0, true_sigma, sigma_prior, mu_prior)
        mu_d = m1 - m0
        sd_d = sqrt(v1 + v0)

        p_raw_next = cdf(Normal(0, 1), mu_d / max(sd_d, eps()))
        p_next = apply_tpp_and_direction(p_raw_next, i, Tsize, tp, tpp, decreasing)

        results.N1[i] = N1
        results.N2[i] = N0
        results.mu_d_t[i] = mu_d
        results.sigma_dt[i] = sd_d
        results.allocation_prob[i] = p_this
        results.allocation_prob_next[i] = p_next
        results.Y[i] = y
        results.a[i] = a
        results.y_mean_1[i] = sum1 / N1
        results.y_mean_2[i] = sum0 / N0

        p_this = p_next
    end

    return results
end

################################################################################
# 3) One-shot trial: Randomization test + t-test + allocation test
################################################################################

@everywhere function run_single_trial_all_tests(
    n_randomizations::Int,
    Tsize::Int,
    true_mu_1::Float64,
    true_mu_0::Float64,
    true_sigma::Float64,
    sigma_prior::Float64,
    mu_prior::Float64,
    N_init::Int,
    tp::Float64,
    alpha_level::Float64,
    run_in::Int,
    tpp::Int;
    decreasing::Bool=false
)
    null_t = Vector{Float64}(undef, n_randomizations)
    null_U = Vector{Float64}(undef, n_randomizations)
    null_Z = Vector{Float64}(undef, n_randomizations)

    # simulate observed trials
    trial_HA = TS_trial_simulate_df_kv(
        Tsize, true_mu_1, true_mu_0, true_sigma, sigma_prior, mu_prior, tp, N_init;
        run_in=run_in, tpp=tpp, decreasing=decreasing
    )
    trial_H0 = TS_trial_simulate_df_kv(
        Tsize, true_mu_0, true_mu_0, true_sigma, sigma_prior, mu_prior, tp, N_init;
        run_in=run_in, tpp=tpp, decreasing=decreasing
    )

    # --- observed stats (HA) ---
    a_HA = getfield(trial_HA, :a)
    y_HA = getfield(trial_HA, :Y)
    g1_HA = a_HA .== 1
    g0_HA = a_HA .== 0
    n1_HA = sum(g1_HA)
    n0_HA = sum(g0_HA)

    t_obs_HA = EqualVarianceTTest(y_HA[g1_HA], y_HA[g0_HA]).t
    U_obs_HA = MannWhitneyUTest(y_HA[g1_HA], y_HA[g0_HA]).U
    Z_obs_HA = (mean(y_HA[g1_HA]) - mean(y_HA[g0_HA])) / sqrt(true_sigma^2/n1_HA + true_sigma^2/n0_HA)

    # --- randomization null (HA) ---
    for b in 1:n_randomizations
        rnd = run_randomization_kv(Tsize, true_sigma, sigma_prior, mu_prior, N_init, tp, y_HA;
                                   tpp=tpp, decreasing=decreasing)
        a_r = getfield(rnd, :a)
        y_r = getfield(rnd, :Y)
        g1 = a_r .== 1
        g0 = a_r .== 0
        n1r = sum(g1)
        n0r = sum(g0)

        null_t[b] = EqualVarianceTTest(y_r[g1], y_r[g0]).t
        null_U[b] = MannWhitneyUTest(y_r[g1], y_r[g0]).U
        null_Z[b] = (mean(y_r[g1]) - mean(y_r[g0])) / sqrt(true_sigma^2/n1r + true_sigma^2/n0r)
    end

    # Monte Carlo p-values (one-sided)
    if decreasing
        p_t_HA = (1 + sum(null_t .<= t_obs_HA)) / (n_randomizations + 1)
        p_U_HA = (1 + sum(null_U .<= U_obs_HA)) / (n_randomizations + 1)
        p_Z_HA = (1 + sum(null_Z .<= Z_obs_HA)) / (n_randomizations + 1)
    else
        p_t_HA = (1 + sum(null_t .>= t_obs_HA)) / (n_randomizations + 1)
        p_U_HA = (1 + sum(null_U .>= U_obs_HA)) / (n_randomizations + 1)
        p_Z_HA = (1 + sum(null_Z .>= Z_obs_HA)) / (n_randomizations + 1)
    end

    res_pwr_rand_t = (p_t_HA <= alpha_level) ? 1 : 0
    res_pwr_rand_U = (p_U_HA <= alpha_level) ? 1 : 0
    res_pwr_rand_Z = (p_Z_HA <= alpha_level) ? 1 : 0

    # --- observed stats (H0) ---
    a_H0 = getfield(trial_H0, :a)
    y_H0 = getfield(trial_H0, :Y)
    g1_H0 = a_H0 .== 1
    g0_H0 = a_H0 .== 0
    n1_H0 = sum(g1_H0)
    n0_H0 = sum(g0_H0)

    t_obs_H0 = EqualVarianceTTest(y_H0[g1_H0], y_H0[g0_H0]).t
    U_obs_H0 = MannWhitneyUTest(y_H0[g1_H0], y_H0[g0_H0]).U
    Z_obs_H0 = (mean(y_H0[g1_H0]) - mean(y_H0[g0_H0])) / sqrt(true_sigma^2/n1_H0 + true_sigma^2/n0_H0)

    # --- randomization null (H0) ---
    for b in 1:n_randomizations
        rnd = run_randomization_kv(Tsize, true_sigma, sigma_prior, mu_prior, N_init, tp, y_H0;
                                   tpp=tpp, decreasing=decreasing)
        a_r = getfield(rnd, :a)
        y_r = getfield(rnd, :Y)
        g1 = a_r .== 1
        g0 = a_r .== 0
        n1r = sum(g1)
        n0r = sum(g0)

        null_t[b] = EqualVarianceTTest(y_r[g1], y_r[g0]).t
        null_U[b] = MannWhitneyUTest(y_r[g1], y_r[g0]).U
        null_Z[b] = (mean(y_r[g1]) - mean(y_r[g0])) / sqrt(true_sigma^2/n1r + true_sigma^2/n0r)
    end

    if decreasing
        p_t_H0 = (1 + sum(null_t .<= t_obs_H0)) / (n_randomizations + 1)
        p_U_H0 = (1 + sum(null_U .<= U_obs_H0)) / (n_randomizations + 1)
        p_Z_H0 = (1 + sum(null_Z .<= Z_obs_H0)) / (n_randomizations + 1)
    else
        p_t_H0 = (1 + sum(null_t .>= t_obs_H0)) / (n_randomizations + 1)
        p_U_H0 = (1 + sum(null_U .>= U_obs_H0)) / (n_randomizations + 1)
        p_Z_H0 = (1 + sum(null_Z .>= Z_obs_H0)) / (n_randomizations + 1)
    end

    res_alpha_rand_t = (p_t_H0 <= alpha_level) ? 1 : 0
    res_alpha_rand_U = (p_U_H0 <= alpha_level) ? 1 : 0
    res_alpha_rand_Z = (p_Z_H0 <= alpha_level) ? 1 : 0

    # t-test (Welch critical value)
    df_H0 = DataFrame(trial_H0)
    _, crit_H0 = get_df_and_critical_value(df_H0, alpha_level; decreasing=decreasing)
    res_alpha_ttest = t_test(df_H0, crit_H0; decreasing=decreasing)

    df_HA = DataFrame(trial_HA)
    _, crit_HA = get_df_and_critical_value(df_HA, alpha_level; decreasing=decreasing)
    res_pwr_ttest = t_test(df_HA, crit_HA; decreasing=decreasing)

    # Allocation test (allocation_prob_next, guarded by run_in)
    start_idx = max(run_in, 1)
    allocation_prob_H0 = sum(getfield(trial_H0, :allocation_prob_next)[start_idx:end])
    allocation_prob_HA = sum(getfield(trial_HA, :allocation_prob_next)[start_idx:end])
    ens_H0 = maximum(getfield(trial_H0, :N1))
    ens_HA = maximum(getfield(trial_HA, :N1))

    return (
        ens_H0, ens_HA,
        res_pwr_rand_t, res_alpha_rand_t,
        res_pwr_rand_U, res_alpha_rand_U,
        res_pwr_rand_Z, res_alpha_rand_Z,
        res_pwr_ttest,  res_alpha_ttest,
        allocation_prob_H0, allocation_prob_HA
    )
end

################################################################################
# 4) Many trials (distributed)
################################################################################

@everywhere function run_multiple_trials_all_tests_dist(;
    n_trials::Int,
    n_randomizations::Int,
    Tsize::Int,
    true_mu_1::Float64,
    true_mu_0::Float64,
    true_sigma::Float64,
    sigma_prior::Float64,
    mu_prior::Float64,
    N_init::Int,
    tp::Float64,
    alpha_level::Float64,
    run_in::Int,
    tpp::Int,
    seed::Union{Nothing,Int}=nothing,
    decreasing::Bool=false
)
    results = pmap(1:n_trials) do trial_id
        if seed !== nothing
            Random.seed!(seed + trial_id)
        else
            Random.seed!()
        end
        run_single_trial_all_tests(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            sigma_prior, mu_prior, N_init, tp, alpha_level, run_in, tpp;
            decreasing=decreasing
        )
    end

    res_ens_H0         = [r[1]  for r in results]
    res_ens_HA         = [r[2]  for r in results]
    res_pwr_rand_t     = [r[3]  for r in results]
    res_alpha_rand_t   = [r[4]  for r in results]
    res_pwr_rand_U     = [r[5]  for r in results]
    res_alpha_rand_U   = [r[6]  for r in results]
    res_pwr_rand_Z     = [r[7]  for r in results]
    res_alpha_rand_Z   = [r[8]  for r in results]
    res_pwr_ttest      = [r[9]  for r in results]
    res_alpha_ttest    = [r[10] for r in results]
    allocation_prob_H0 = [r[11] for r in results]
    allocation_prob_HA = [r[12] for r in results]

    res_ens_H0    = mean(res_ens_H0)
    res_ens_HA    = mean(res_ens_HA)
    pwr_rand_t    = mean(res_pwr_rand_t)
    alpha_rand_t  = mean(res_alpha_rand_t)
    pwr_rand_U    = mean(res_pwr_rand_U)
    alpha_rand_U  = mean(res_alpha_rand_U)
    pwr_rand_Z    = mean(res_pwr_rand_Z)
    alpha_rand_Z  = mean(res_alpha_rand_Z)
    pwr_ttest     = mean(res_pwr_ttest)
    alpha_ttest   = mean(res_alpha_ttest)

    allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_H0) / n_trials

    return res_ens_H0,
           res_ens_HA,
           pwr_rand_t,
           alpha_rand_t,
           pwr_rand_U,
           alpha_rand_U,
           pwr_rand_Z,
           alpha_rand_Z,
           pwr_ttest,
           alpha_ttest,
           pwr_allo_test,
           alpha_allo_test
end

################################################################################
# 5) Allocation-only simulation
################################################################################

@everywhere function update_values_complete!(
    N1::Int, N2::Int, Y_sum_1::Float64, Y_sum_0::Float64, allocation_prob::Float64,
    true_mu_1::Float64, true_mu_0::Float64, true_sigma::Float64,
    sigma_prior::Float64, mu_prior::Float64, tp::Float64
)
    a = rand(Binomial(1, allocation_prob))

    if a == 1
        N1 += 1
        Y = rand(Normal(true_mu_1, true_sigma))
        Y_sum_1 += Y
    else
        N2 += 1
        Y = rand(Normal(true_mu_0, true_sigma))
        Y_sum_0 += Y
    end

    denom_1 = true_sigma^2 + N1 * sigma_prior^2
    denom_2 = true_sigma^2 + N2 * sigma_prior^2
    mu_d_t = ((true_sigma^2 * mu_prior + sigma_prior^2 * Y_sum_1) / denom_1) -
             ((true_sigma^2 * mu_prior + sigma_prior^2 * Y_sum_0) / denom_2)
    sigma_2_dt = (sigma_prior^2 * true_sigma^2 / denom_1) +
                 (sigma_prior^2 * true_sigma^2 / denom_2)

    allocation_prob = cdf(Normal(0, 1), mu_d_t / sqrt(sigma_2_dt))
    allocation_prob = (allocation_prob^tp) / ((allocation_prob^tp) + (1 - allocation_prob)^tp)

    y_mean_1 = Y_sum_1 / max(N1, 1)
    y_mean_2 = Y_sum_0 / max(N2, 1)

    return N1, N2, Y_sum_1, Y_sum_0, allocation_prob, Y, mu_d_t, sqrt(sigma_2_dt), y_mean_1, y_mean_2, a
end

@everywhere function run_single_trial_t_test(
    Tsize::Int,
    true_mu_1::Float64, true_mu_0::Float64, true_sigma::Float64,
    sigma_prior::Float64, mu_prior::Float64, N_init::Int, tp::Float64
)
    N1, N2 = 0, 0
    Y_sum_1, Y_sum_0 = 0.0, 0.0
    allocation_prob = 0.5

    trial_results = (
        N1 = Vector{Int}(undef, Tsize),
        N2 = Vector{Int}(undef, Tsize),
        mu_d_t = Vector{Union{Missing, Float64}}(undef, Tsize),
        sigma_dt = Vector{Union{Missing, Float64}}(undef, Tsize),
        allocation_prob = Vector{Float64}(undef, Tsize),
        Y = Vector{Float64}(undef, Tsize),
        y_mean_1 = Vector{Float64}(undef, Tsize),
        y_mean_2 = Vector{Float64}(undef, Tsize),
        a = Vector{Int}(undef, Tsize)
    )

    assignments = block_randomization(N_init)
    for i in 1:N_init
        a = assignments[i]
        if a == 1
            N1 += 1
            Y = rand(Normal(true_mu_1, true_sigma))
            Y_sum_1 += Y
        else
            N2 += 1
            Y = rand(Normal(true_mu_0, true_sigma))
            Y_sum_0 += Y
        end

        allocation_prob = 0.5
        y_mean_1 = Y_sum_1 / max(N1, 1)
        y_mean_2 = Y_sum_0 / max(N2, 1)

        trial_results.N1[i] = N1
        trial_results.N2[i] = N2
        trial_results.mu_d_t[i] = missing
        trial_results.sigma_dt[i] = missing
        trial_results.allocation_prob[i] = allocation_prob
        trial_results.Y[i] = Y
        trial_results.y_mean_1[i] = y_mean_1
        trial_results.y_mean_2[i] = y_mean_2
        trial_results.a[i] = a
    end

    for i in (N_init+1):Tsize
        N1, N2, Y_sum_1, Y_sum_0, allocation_prob, Y, mu_d_t, sigma_dt, y_mean_1, y_mean_2, a =
            update_values_complete!(
                N1, N2, Y_sum_1, Y_sum_0, allocation_prob,
                true_mu_1, true_mu_0, true_sigma, sigma_prior, mu_prior, tp
            )

        trial_results.N1[i] = N1
        trial_results.N2[i] = N2
        trial_results.mu_d_t[i] = mu_d_t
        trial_results.sigma_dt[i] = sigma_dt
        trial_results.allocation_prob[i] = allocation_prob
        trial_results.Y[i] = Y
        trial_results.y_mean_1[i] = y_mean_1
        trial_results.y_mean_2[i] = y_mean_2
        trial_results.a[i] = a
    end

    return trial_results
end

@everywhere function run_single_trial_allocation_tests(
    Tsize::Int, true_mu_1::Float64, true_mu_0::Float64, true_sigma::Float64,
    sigma_prior::Float64, mu_prior::Float64, N_init::Int, tp::Float64,
    alpha_level::Float64, run_in::Int
)
    trial_HA = run_single_trial_t_test(Tsize, true_mu_1, true_mu_0, true_sigma, sigma_prior, mu_prior, N_init, tp)
    trial_H0 = run_single_trial_t_test(Tsize, true_mu_0, true_mu_0, true_sigma, sigma_prior, mu_prior, N_init, tp)

    start_idx = max(run_in, 1)
    allocation_prob_H0 = sum(getfield(trial_H0, :allocation_prob_next)[start_idx:end])
    allocation_prob_HA = sum(getfield(trial_HA, :allocation_prob_next)[start_idx:end])

    ens_H0 = maximum(getfield(trial_H0, :N1))
    ens_HA = maximum(getfield(trial_HA, :N1))

    return (allocation_prob_H0, allocation_prob_HA, ens_H0, ens_HA)
end

@everywhere function run_multiple_trials_allocation_test_dist(;
    n_trials::Int,
    Tsize::Int,
    true_mu_1::Float64,
    true_mu_0::Float64,
    true_sigma::Float64,
    sigma_prior::Float64,
    mu_prior::Float64,
    N_init::Int,
    tp::Float64,
    alpha_level::Float64,
    run_in::Int
)
    results = pmap(1:n_trials) do _
        run_single_trial_allocation_tests(
            Tsize, true_mu_1, true_mu_0, true_sigma,
            sigma_prior, mu_prior, N_init, tp, alpha_level, run_in
        )
    end

    allocation_prob_H0   = [r[1] for r in results]
    allocation_prob_HA   = [r[2] for r in results]
    ens_H0               = [r[3] for r in results]
    ens_HA               = [r[4] for r in results]

    allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_H0) / n_trials

    return pwr_allo_test, mean(ens_HA), mean(ens_H0), alpha_allo_test
end
