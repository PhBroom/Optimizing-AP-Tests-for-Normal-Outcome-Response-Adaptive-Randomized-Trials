using Distributed
using DataFrames
using Distributions
using Statistics
using QuadGK
using StatsBase
using HypothesisTests
using FastGaussQuadrature

# Missing dependency functions
function convert_gamma_to_chisq(gpar)
    return (
        mu = gpar.m,
        kappa = gpar.V,      # Should be V, not 1/V
        nu = 2 * gpar.a,
        sigsq = gpar.b / gpar.a
    )
end

function block_randomization(N::Int)
    # Ensure N is even for equal allocation to 2 groups
    if N % 2 != 0
        error("N must be even for equal block randomization into 2 groups.")
    end

    # Create blocks of assignments
    block = [0, 1]
    num_blocks = div(N, 2)

    # Repeat and shuffle blocks
    assignments = vcat([block for _ in 1:num_blocks]...)
    shuffle!(assignments)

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

    n1 = length(Y_a1)
    n2 = length(Y_a0)
    mean1 = mean(Y_a1)
    mean2 = mean(Y_a0)
    var1 = var(Y_a1, corrected=true)
    var2 = var(Y_a0, corrected=true)

    # Pooled standard deviation
    sp = sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1 + n2 - 2))

    # t-test statistic
    t_stat = (mean1 - mean2) / (sp * sqrt(1/n1 + 1/n2))

    if decreasing == true
        reject = t_stat < critical_value ? 1 : 0
    else
        reject = t_stat > critical_value ? 1 : 0
    end
end

# Adapted FixedPopulation structure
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

# ADAPTED draw_sample! function: draws from a fixed sequence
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

@everywhere function pgreater_NIX(par1, par2; n::Int = 4)
    # constants
    mu1, kappa1, nu1, sigsq1 = par1.mu, par1.kappa, par1.nu, par1.sigsq
    mu2, kappa2, nu2, sigsq2 = par2.mu, par2.kappa, par2.nu, par2.sigsq

    s1 = sqrt(sigsq1 / kappa1)
    s2 = sqrt(sigsq2 / kappa2)

    d1 = TDist(nu1)
    d2 = TDist(nu2)

    # Gauss–Legendre nodes/weights on [-1,1]
    u, w = gausslegendre(n)

    acc = 0.0
    @inbounds for i in eachindex(u, w)
        ui  = u[i]
        wi  = w[i]
        theta = (pi / 2) * ui
        t   = tan(theta)
        jac = (pi / 2) / cos(theta)^2   # dt/du

        z = ((mu1 - mu2) + s1 * t) / s2
        acc += wi * cdf(d2, z) * pdf(d1, t) * jac
    end

    return acc
end



@everywhere function TS_trial_simulate_df_unkv(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int = 0,
    decreasing::Bool = true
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
    Y_vals = zeros(Float64, result_size)
    a_vals = zeros(Int, result_size)

    obs_group_1_Y = Float64[]
    sizehint!(obs_group_1_Y, result_size)
    obs_group_2_Y = Float64[]
    sizehint!(obs_group_2_Y, result_size)

    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    # helper: temper p given "i_for_tpp"
    temper_prob(p::Float64, i_for_tpp::Int)::Float64 = begin
        p = clamp(p, 1e-5, 1 - 1e-5)
        if tpp == 0
            (p^tp) / (p^tp + (1 - p)^tp)
        else
            pow = i_for_tpp / (2 * Tsize)
            p_allo_1 = p^pow / (p^pow + (1 - p)^pow)
            p_allo_2 = (1 - p)^pow / ((1 - p)^pow + p^pow)
            p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
        end
    end

    N1, N2 = 0, 0
    assignments = block_randomization(N_init)

    for (i, a) in enumerate(assignments)
        if a == 1
            N1 += 1
            Y = rand(Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(Normal(true_mu_2, true_sigma))
            push!(obs_group_2_Y, Y)
        end

        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y
        a_vals[i] = a
    end

    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)

    allocation_prob_this = pgreater_NIX(upd_1_x, upd_2_x)
    allocation_prob_this = temper_prob(allocation_prob_this, N_init)
    if decreasing
        allocation_prob_this = 1 - allocation_prob_this
    end

    for i in (N_init + 1):result_size
        a = rand() < allocation_prob_this ? 1 : 0

        if a == 1
            N1 += 1
            Y = rand(Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(Normal(true_mu_2, true_sigma))
            push!(obs_group_2_Y, Y)
        end

        upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
        upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)

        allocation_prob_next = pgreater_NIX(upd_1_x, upd_2_x)
        allocation_prob_next = temper_prob(allocation_prob_next, i)
        if decreasing
            allocation_prob_next = 1 - allocation_prob_next
        end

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
        Y = Y_vals,
        a = a_vals
    )
end


# ADAPTED run_randomization_unkv_2 - uses FixedPopulation correctly
@everywhere function run_randomization_unkv_2(
    Tsize::Int,
    true_sigma::Float64,
    par_1::NamedTuple,
    par_2::NamedTuple,
    N_init::Int,
    tp::Float64,
    population_init::Vector{Float64};
    decreasing::Bool = false,
    tpp::Int = 0
)
    # IMPORTANT: create a FixedPopulation object instead of a simple copy
    population_y = FixedPopulation(population_init)
    allocation_prob = 0.5

    result_size = Tsize

    # Pre-allocate arrays for DataFrame columns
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
    Y_vals = zeros(Float64, result_size)
    a_vals = zeros(Int, result_size)

    obs_group_1_Y = Vector{Float64}(undef, 0)
    sizehint!(obs_group_1_Y, result_size)
    obs_group_2_Y = Vector{Float64}(undef, 0)
    sizehint!(obs_group_2_Y, result_size)

    # Convert parameters only once
    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    # Initialize counters and parameters
    N1, N2 = 0, 0
    assignments = block_randomization(N_init)

    for (i, a) in enumerate(assignments)
        # Draw from the fixed sequence
        Y, population_y = draw_sample!(population_y)
        
        if a == 1
            N1 += 1
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            push!(obs_group_2_Y, Y)
        end

        # Store results for initial assignments
        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y
        a_vals[i] = a
    end

    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)

    allocation_prob_this = pgreater_NIX(upd_1_x, upd_2_x)

    if tpp == 0
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        allocation_prob_this =
            (allocation_prob_this^tp) /
            ((allocation_prob_this^tp) + (1 - allocation_prob_this)^tp)
    else
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)

        p_allo_1 =
            allocation_prob_this^(N_init / (2 * Tsize)) /
            (allocation_prob_this^(N_init / (2 * Tsize)) + (1 - allocation_prob_this)^(N_init / (2 * Tsize)))

        p_allo_2 =
            (1 - allocation_prob_this)^(N_init / (2 * Tsize)) /
            ((1 - allocation_prob_this)^(N_init / (2 * Tsize)) + allocation_prob_this^(N_init / (2 * Tsize)))

        allocation_prob_this = p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
    end

    if decreasing == true
        allocation_prob_this = 1 - allocation_prob_this
    else
        allocation_prob_this = allocation_prob_this
    end

    for i in (N_init + 1):result_size
        # Generate assignment based on current probability
        a = rand() < allocation_prob_this ? 1 : 0

        # Draw the NEXT outcome from the fixed sequence
        Y, population_y = draw_sample!(population_y)

        # Process assignment and update values
        if a == 1
            N1 += 1
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            push!(obs_group_2_Y, Y)
        end

        # Update parameters
        upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
        upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
        allocation_prob_next = pgreater_NIX(upd_1_x, upd_2_x)

        # Store results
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
        Y_vals[i] = Y
        a_vals[i] = a

        allocation_prob_this = allocation_prob_next

        if tpp == 0
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            allocation_prob_this =
                (allocation_prob_this^tp) /
                ((allocation_prob_this^tp) + (1 - allocation_prob_this)^tp)
        else
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)

            p_allo_1 =
                allocation_prob_this^(i / (2 * Tsize)) /
                (allocation_prob_this^(i / (2 * Tsize)) + (1 - allocation_prob_this)^(i / (2 * Tsize)))

            p_allo_2 =
                (1 - allocation_prob_this)^(i / (2 * Tsize)) /
                ((1 - allocation_prob_this)^(i / (2 * Tsize)) + allocation_prob_this^(i / (2 * Tsize)))

            allocation_prob_this = p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
        end

        # flip after tempering
        if decreasing == true
            allocation_prob_this = 1 - allocation_prob_this
        else
            allocation_prob_this = allocation_prob_this
        end

        # store prob AFTER observing patient i (tempered + flipped)
        allocation_prob_vals[i] = allocation_prob_this
    end

    trial_results = DataFrame(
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
        Y = Y_vals,
        a = a_vals
    )

    trial_results
end




@everywhere function run_single_trial_all_tests_unkv_faster_2(
    n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma, par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing
)
    null_t_dist = Vector{Float64}(undef, n_randomizations)
    null_U_dist = Vector{Float64}(undef, n_randomizations)
    null_Z_dist = Vector{Float64}(undef, n_randomizations)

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
        decreasing = decreasing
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
        decreasing = decreasing
    )

    # Randomization Test for HA


    a_values_HA = trial_data_HA.a
    y_values_HA = trial_data_HA.Y
    mask_group1_HA = a_values_HA .== 1
    mask_group2_HA = a_values_HA .== 0
    n1 = sum(mask_group1_HA)
    n2 = sum(mask_group2_HA)
    original_t_HA = EqualVarianceTTest(y_values_HA[mask_group1_HA], y_values_HA[mask_group2_HA]).t

    for i in 1:n_randomizations
        random_data = run_randomization_unkv_2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA; decreasing = decreasing,tpp = tpp)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
    end

    if decreasing
        p_rand_t = (1 + sum(null_t_dist .<= original_t_HA)) / (n_randomizations + 1)
        res_pwr_rand_t = (p_rand_t <= alpha_level) ? 1 : 0
    else
        p_rand_t = (1 + sum(null_t_dist .>= original_t_HA)) / (n_randomizations + 1)
        res_pwr_rand_t = (p_rand_t <= alpha_level) ? 1 : 0
    end


    # Randomization Test for H0
    a_values_H0 = trial_data_H0.a
    y_values_H0 = trial_data_H0.Y
    mask_group1_H0 = a_values_H0 .== 1
    mask_group2_H0 = a_values_H0 .== 0
    n1 = sum(mask_group1_H0)
    n2 = sum(mask_group2_H0)
    original_t_H0 = EqualVarianceTTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).t
    
    for i in 1:n_randomizations
        random_data = run_randomization_unkv_2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0; decreasing = decreasing, tpp = tpp)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
    end

    if decreasing
        p_rand_t = (1 + sum(null_t_dist .<= original_t_H0)) / (n_randomizations + 1)
        res_alpha_rand_t = (p_rand_t <= alpha_level) ? 1 : 0
    else
        p_rand_t = (1 + sum(null_t_dist .>= original_t_H0)) / (n_randomizations + 1)
        res_alpha_rand_t = (p_rand_t <= alpha_level) ? 1 : 0
    end


    # T-test
    test_df_H0 = DataFrame(trial_data_H0)
    df_H0, crit_H0 = get_df_and_critical_value(test_df_H0, alpha_level, decreasing)
    res_alpha_ttest = t_test(test_df_H0, crit_H0, decreasing)


    test_df_HA = DataFrame(trial_data_HA)
    df_HA, crit_HA = get_df_and_critical_value(test_df_HA, alpha_level, decreasing)
    res_pwr_ttest = t_test(test_df_HA, crit_HA, decreasing)

    # Allocation Test
    allocation_prob_H0 = sum(trial_data_H0.allocation_prob_this[run_in:end])
    allocation_prob_HA = sum(trial_data_HA.allocation_prob_this[run_in:end])
    ens_H0 = maximum(trial_data_H0.N1)
    ens_HA = maximum(trial_data_HA.N1)


    return (
        ens_H0, ens_HA, res_pwr_rand_t, res_alpha_rand_t,
        res_pwr_ttest, res_alpha_ttest, 
        allocation_prob_H0, allocation_prob_HA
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
    seed::Union{Nothing,Int}=nothing
)
    # Each trial runs on a worker, whose task-local RNG is seeded deterministically.
    results = pmap(1:n_trials) do trial_id
        if seed !== nothing
            Random.seed!(seed + trial_id)   # reproducible
        else
            Random.seed!()                  # independent, non-deterministic
        end
        run_single_trial_all_tests_unkv_faster_2(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing
        )
    end

    # Unpack results
    res_ens_H0         = [r[1]  for r in results]
    res_ens_HA         = [r[2]  for r in results]
    res_pwr_rand_t     = [r[3]  for r in results]
    res_alpha_rand_t   = [r[4]  for r in results]
    res_pwr_ttest      = [r[5]  for r in results]
    res_alpha_ttest    = [r[6] for r in results]
    allocation_prob_H0 = [r[7] for r in results]
    allocation_prob_HA = [r[8] for r in results]

    # Summary stats
    res_ens_H0    = mean(res_ens_H0)
    res_ens_HA    = mean(res_ens_HA)
    pwr_rand_t    = mean(res_pwr_rand_t)
    alpha_rand_t  = mean(res_alpha_rand_t)
    pwr_ttest     = mean(res_pwr_ttest)
    alpha_ttest   = mean(res_alpha_ttest)

    allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_H0) / n_trials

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
    seed::Union{Nothing,Int}=nothing,
    n_boot::Int=2000
)
    results = pmap(1:n_trials) do trial_id
        if seed !== nothing
            Random.seed!(seed + trial_id)
        else
            Random.seed!()
        end
        run_single_trial_all_tests_unkv_faster_2(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing
        )
    end

    # Unpack
    res_ens_H0         = [r[1] for r in results]
    res_ens_HA         = [r[2] for r in results]
    res_pwr_rand_t     = [r[3] for r in results]
    res_alpha_rand_t   = [r[4] for r in results]
    res_pwr_ttest      = [r[5] for r in results]
    res_alpha_ttest    = [r[6] for r in results]
    allocation_prob_H0 = [r[7] for r in results]
    allocation_prob_HA = [r[8] for r in results]

    # Point estimates
    ens_H0_mean   = mean(res_ens_H0)
    ens_HA_mean   = mean(res_ens_HA)
    pwr_rand_t    = mean(res_pwr_rand_t)
    alpha_rand_t  = mean(res_alpha_rand_t)
    pwr_ttest     = mean(res_pwr_ttest)
    alpha_ttest   = mean(res_alpha_ttest)

    allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo_test   = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
    alpha_allo_test = count(x -> x > allo_critical_value, allocation_prob_H0) / n_trials

    # ── MC-SEs ──

    # 1) Randomization test: binomial SE
    mcse_pwr_rand   = sqrt(pwr_rand_t   * (1 - pwr_rand_t)   / n_trials)
    mcse_alpha_rand = sqrt(alpha_rand_t  * (1 - alpha_rand_t) / n_trials)

    # 2) t-test: binomial SE
    mcse_pwr_tt     = sqrt(pwr_ttest  * (1 - pwr_ttest)  / n_trials)
    mcse_alpha_tt   = sqrt(alpha_ttest * (1 - alpha_ttest) / n_trials)

    # 3) AP test: two-sample bootstrap MCSE (H0 and HA resampled independently)
    boot_powers = Vector{Float64}(undef, n_boot)
    boot_alphas = Vector{Float64}(undef, n_boot)
    for b in 1:n_boot
        idx_h0 = rand(1:n_trials, n_trials)
        idx_ha = rand(1:n_trials, n_trials)
        h0_boot = allocation_prob_H0[idx_h0]
        ha_boot = allocation_prob_HA[idx_ha]
        c_boot  = quantile(h0_boot, 1 - alpha_level)
        boot_powers[b] = count(x -> x > c_boot, ha_boot) / n_trials
        boot_alphas[b] = count(x -> x > c_boot, h0_boot) / n_trials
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

