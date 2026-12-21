# functions_unkv_dist.jl
using Distributed
using DataFrames
using Distributions
using Statistics
using QuadGK
using StatsBase
using HypothesisTests

# Method 1: Direct transformation approach
function sample_negative_inverse_chi2(mu, kappa, nu, sigsq, n_samples=1)
    """
    Sample from negative inverse chi-squared distribution
    
    Parameters:
    mu: location parameter 
    kappa: precision parameter
    nu: degrees of freedom
    sigsq: scale parameter
    """
    # Sample from inverse chi-squared distribution
    # First sample from chi-squared, then invert
    chi2_dist = Chisq(nu)
    chi2_samples = rand(chi2_dist, n_samples)
    inv_chi2_samples = (nu * sigsq) ./ chi2_samples
    
    # Transform to negative inverse chi-squared
    # Y = mu - sqrt(inv_chi2_samples / kappa) * Z where Z ~ N(0,1)
    z_samples = randn(n_samples)
    samples = mu .- sqrt.(inv_chi2_samples ./ kappa) .* z_samples
    
    return samples
end

# Method 2: Using scaled inverse chi-squared directly
function sample_scaled_inverse_chi2_method(mu, kappa, nu, sigsq, n_samples=1000)
    """
    Alternative method using InverseGamma distribution
    """
    # Inverse chi-squared is related to InverseGamma
    # Inv-Chi2(nu, sigsq) = InverseGamma(nu/2, nu*sigsq/2)
    inv_gamma_dist = InverseGamma(nu/2, nu*sigsq/2)
    inv_chi2_samples = rand(inv_gamma_dist, n_samples)
    
    # Apply transformation
    z_samples = randn(n_samples)
    samples = mu .- sqrt.(inv_chi2_samples ./ kappa) .* z_samples
    
    return samples
end

# Method 3: Using Normal-Inverse-Gamma conjugate relationship
function sample_via_normal_inverse_gamma(mu, kappa, nu, sigsq, n_samples=1000)
    """
    Sample using normal-inverse-gamma conjugate prior
    """
    # Sample precision tau from Gamma(nu/2, nu*sigsq/2)
    # Note: Gamma in Distributions.jl uses shape and rate parameterization
    tau_samples = rand(Gamma(nu/2, 2/(nu*sigsq)), n_samples)
    
    # Sample from normal given tau
    samples = [rand(Normal(mu, 1/sqrt(kappa * tau))) for tau in tau_samples]
    
    return samples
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

# pnichisq_mu function
function pnichisq_mu(x, par)
    m = (x - par.mu) / sqrt(par.sigsq / par.kappa)
    return cdf(TDist(par.nu), m)
end

# dnichisq_mu function
function dnichisq_mu(x, par; kwargs...)
    m = (x - par.mu) / sqrt(par.sigsq / par.kappa)
    return pdf(TDist(par.nu), m; kwargs...) / sqrt(par.sigsq / par.kappa)
end

function convert_gamma_to_chisq(gpar)
    return (
        mu = gpar.m,
        kappa = gpar.V,      # Should be V, not 1/V
        nu = 2 * gpar.a,
        sigsq = gpar.b / gpar.a
    )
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

function pgreater_NIX(par1, par2; kwargs...)
    # Define the function to integrate
    f(x) = pnichisq_mu(x, par2) * dnichisq_mu(x, par1)
    
    # Extract parameters
    m = par1.mu
    s = sqrt(par1.sigsq / par1.kappa + par2.sigsq / par2.kappa) + abs(par1.mu - par2.mu)
    
    # Perform the integration
    result, _ = quadgk(f, m - 3 * s, m + 3 * s; rtol=1e-4, maxevals=100)
    return result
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

function rand_normal_invchisq(mu, kappa, nu, sigsq)
    # convert to float just in case
    mu     = float(mu)
    kappa  = float(kappa)
    nu     = float(nu)
    sigsq  = float(sigsq)

    chi2   = rand(Chisq(nu))
    sigma2 = (nu * sigsq) / chi2
    mu_draw = rand(Normal(mu, sqrt(sigma2 / kappa)))

    return mu_draw, sigma2
end


struct NIXParams{T<:Real}
    mu::T
    kappa::T
    nu::T
    sigsq::T
end

NIXParams(mu::Real, kappa::Real, nu::Real, sigsq::Real) = begin
    T = float(promote_type(typeof(mu), typeof(kappa), typeof(nu), typeof(sigsq)))
    NIXParams{T}(T(mu), T(kappa), T(nu), T(sigsq))
end


# -- Option A: Hierarchical sampler --
function rand_obs_hier(par::NIXParams; rng=Random.default_rng())
    @assert par.kappa > 0 && par.nu > 0 && par.sigsq > 0 "kappa, nu, sigsq must be positive"
    # promote to a common floating type internally for Distributions
    T = float(promote_type(typeof(par.mu), typeof(par.kappa), typeof(par.nu), typeof(par.sigsq)))
    ν  = T(par.nu)
    σ² = (ν * T(par.sigsq)) / rand(rng, Chisq(ν))
    μ  = rand(rng, Normal(T(par.mu), sqrt(σ² / T(par.kappa))))
    return rand(rng, Normal(μ, sqrt(σ²)))
end

# -- Option B: Direct predictive (Student-t) --
function rand_obs_predictive(par::NIXParams; rng=Random.default_rng())
    @assert par.kappa > 0 && par.nu > 0 && par.sigsq > 0 "kappa, nu, sigsq must be positive"
    T = float(promote_type(typeof(par.mu), typeof(par.kappa), typeof(par.nu), typeof(par.sigsq)))
    scale = sqrt(T(par.sigsq) * (T(par.kappa) + one(T)) / T(par.kappa))
    return T(par.mu) + scale * rand(rng, TDist(T(par.nu)))
end

# Draw one x from each and return x1, x2, and an Int flag gt ∈ {0,1}
function compare_once(par1::NIXParams, par2::NIXParams; method::Symbol = :t, rng=Random.default_rng())
    draw = method === :hier ? rand_obs_hier : rand_obs_predictive
    x1 = draw(par1; rng)
    x2 = draw(par2; rng)
    return (x1=x1, x2=x2, gt = Int(x1 > x2))   # 1 if x1>x2 else 0
end

# Convenience: just the 0/1 flag if you don’t need the draws
compare_flag(par1::NIXParams, par2::NIXParams; method::Symbol = :t, rng=Random.default_rng()) =
    Int((method === :hier ? rand_obs_hier(par1; rng) : rand_obs_predictive(par1; rng)) >
        (method === :hier ? rand_obs_hier(par2; rng) : rand_obs_predictive(par2; rng)))


function TS_trial_simulate_df_unkv(;
        
    Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int = 0, decreasing = true
)
    # Pre-allocate memory for results DataFrame
    result_size = Tsize  # patients per trial
    N_init = N_init
    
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
    
    # Pre-allocate vectors with capacity for observations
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
    
    # Process initial assignments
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
        
        # Store results for initial assignments
        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y
        a_vals[i] = a
    end
    
    # Calculate initial updates once after all initial assignments
    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
    allocation_prob_this = pgreater_NIX(upd_1_x, upd_2_x)
    if tpp == 0
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
    else
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        p_allo_1 = 
        allocation_prob_this^(N_init/(2*Tsize))/
        (allocation_prob_this^((N_init)/(2*Tsize)) +   (1-allocation_prob_this)^((N_init)/(2*Tsize))) 

        p_allo_2 = 
        (1-allocation_prob_this)^((N_init)/(2*Tsize))/
        ((1-allocation_prob_this)^((N_init)/(2*Tsize)) +   allocation_prob_this^((N_init)/(2*Tsize))) 

    allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)
    end

    if decreasing == true
        allocation_prob_this = 1 - allocation_prob_this
    end
    
    # Process remaining trials
    for i in (N_init+1):result_size
        # Generate assignment based on current probability
        a = rand() < allocation_prob_this ? 1 : 0
        
        # Process assignment and update values
        if a == 1
            N1 += 1
            Y = rand(Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(Normal(true_mu_2, true_sigma))
            push!(obs_group_2_Y, Y)
        end
        
        # Update parameters
        upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
        upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
        allocation_prob_next = pgreater_NIX(upd_1_x, upd_2_x)

        if decreasing == true
            allocation_prob_next = 1 - allocation_prob_next
        end
        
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
        allocation_prob_vals[i] = allocation_prob_this
        Y_vals[i] = Y
        a_vals[i] = a
        
        allocation_prob_this = allocation_prob_next
        if tpp == 0
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
        else
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            p_allo_1 = 
            allocation_prob_this^(i/(2*Tsize))/
            (allocation_prob_this^((i)/(2*Tsize)) +   (1-allocation_prob_this)^((i)/(2*Tsize))) 

            p_allo_2 = 
            (1-allocation_prob_this)^((i)/(2*Tsize))/
            ((1-allocation_prob_this)^((i)/(2*Tsize)) +   allocation_prob_this^((i)/(2*Tsize))) 


            allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)
        end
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
    
    return trial_results
end


function TS_trial_simulate_unkv_t_test(;
    Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int = 0
)
    # Pre-allocate memory for results DataFrame
    result_size = Tsize  # patients per trial
    N_init = N_init
    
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
    
    # Pre-allocate vectors with capacity for observations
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
    
    # Process initial assignments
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
        
        # Store results for initial assignments
        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y
        a_vals[i] = a
    end
    
    # Calculate initial updates once after all initial assignments
    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
    allocation_prob_this = pgreater_NIX(upd_1_x, upd_2_x)
    if tpp == 0
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
    else
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        p_allo_1 = 
        allocation_prob_this^(N_init/(2*Tsize))/
        (allocation_prob_this^((N_init)/(2*Tsize)) +   (1-allocation_prob_this)^((N_init)/(2*Tsize))) 

        p_allo_2 = 
        (1-allocation_prob_this)^((N_init)/(2*Tsize))/
        ((1-allocation_prob_this)^((N_init)/(2*Tsize)) +   allocation_prob_this^((N_init)/(2*Tsize))) 

    allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)

    end
    
    # Process remaining trials
    for i in (N_init+1):result_size
        # Generate assignment based on current probability
        a = rand() < allocation_prob_this ? 1 : 0
        
        # Process assignment and update values
        if a == 1
            N1 += 1
            Y = rand(Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(Normal(true_mu_2, true_sigma))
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
        allocation_prob_vals[i] = allocation_prob_this
        Y_vals[i] = Y
        a_vals[i] = a
        
        allocation_prob_this = allocation_prob_next
        if tpp == 0
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
        else
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            p_allo_1 = 
            allocation_prob_this^(i/(2*Tsize))/
            (allocation_prob_this^((i)/(2*Tsize)) +   (1-allocation_prob_this)^((i)/(2*Tsize))) 

            p_allo_2 = 
            (1-allocation_prob_this)^((i)/(2*Tsize))/
            ((1-allocation_prob_this)^((i)/(2*Tsize)) +   allocation_prob_this^((i)/(2*Tsize))) 


            allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)
        end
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
    
    group_1 = trial_results[trial_results.a .== 0, :Y]
    group_2 = trial_results[trial_results.a .== 1, :Y]


    t_test_result = EqualVarianceTTest(group_1, group_2)
    ens = maximum(trial_results.N1)
    return t_test_result.t, ens
end

# Single trial function for t-test
function single_trial_t_test(
    Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int
)
    trial_results = TS_trial_simulate_unkv_t_test(
        Tsize = Tsize,
        true_mu_1 = true_mu_1,
        true_mu_2 = true_mu_2,
        true_sigma = true_sigma,
        par_1 = par_1,
        par_2 = par_2,
        tp = tp,
        N_init = N_init,
        run_in = run_in,
        tpp = tpp)
    return trial_results[1], trial_results[2]
end

# Distributed version of run_simulations_trials_t_test
function run_simulations_trials_t_test_dist(;
    num_trials::Int, Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int
)
    results = pmap(_ -> single_trial_t_test(
        Tsize, true_mu_1, true_mu_2, true_sigma,
        par_1, par_2, tp, N_init, run_in, tpp
    ), 1:num_trials)
    
    # Unpack results
    res = [r[1] for r in results]
    res1 = [r[2] for r in results]
    
    return res, res1
end

# Single trial function for allocation probability
function single_trial_ap_simulation(
    Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int
)
    trial_results = TS_trial_simulate_df_unkv(
        Tsize = Tsize,
        true_mu_1 = true_mu_1,
        true_mu_2 = true_mu_2,
        true_sigma = true_sigma,
        par_1 = par_1,
        par_2 = par_2,
        tp = tp,
        N_init = N_init,
        run_in = run_in,
        tpp = tpp)
    
    return sum(trial_results.allocation_prob_this[run_in:end]), maximum(trial_results.N1)
end

# Distributed version of Simulation_TS_AP_Scenario_unkv_multithreading
function Simulation_TS_AP_Scenario_unkv_dist(;
    num_trials::Int, Tsize::Int, 
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, tp::Float64, N_init::Int, run_in::Int, tpp::Int
)
    results = pmap(_ -> single_trial_ap_simulation(
        Tsize, true_mu_1, true_mu_2, true_sigma,
        par_1, par_2, tp, N_init, run_in, tpp
    ), 1:num_trials)
    
    # Unpack results
    res = [r[1] for r in results]
    res1 = [r[2] for r in results]
    
    return res, res1
end

# Distributed version of APtest_pwr_ens_simulation_unkv_multithreading
function APtest_pwr_ens_simulation_unkv_dist(; 
    num_trials, Tsize, true_mu_1_HA, true_mu_1_H0, true_mu_2, true_sigma, 
    par_1, par_2, N_init, tp, run_in, tpp
)
    res_H0 = Simulation_TS_AP_Scenario_unkv_dist(
            num_trials = num_trials,
            Tsize = Tsize,
            true_mu_1 = true_mu_1_H0,
            true_mu_2 = true_mu_2,
            true_sigma = true_sigma,
            par_1 = par_1,
            par_2 = par_2,
            tp = tp,
            N_init = N_init,
            run_in = run_in,
            tpp = tpp)
    
    res_HA = Simulation_TS_AP_Scenario_unkv_dist(
            num_trials = num_trials,
            Tsize = Tsize,
            true_mu_1 = true_mu_1_HA,
            true_mu_2 = true_mu_2,
            true_sigma = true_sigma,
            par_1 = par_1,
            par_2 = par_2,
            tp = tp,
            N_init = N_init,
            run_in = run_in,
            tpp = tpp)
    
    critical_value = percentile(res_H0[1], 90)
    power = count(x -> x > critical_value, res_HA[1]) / length(res_HA[1])
    ens = mean(res_HA[2])
    
    return power, ens
end

# Distributed version of T_test_adjcrit_pwr_ens_simulation_unkv_multithreading
function T_test_adjcrit_pwr_ens_simulation_unkv_dist(; 
    num_trials, Tsize, true_mu_1_HA, true_mu_1_H0, true_mu_2, true_sigma, 
    par_1, par_2, N_init, tp, run_in, tpp
)
    res_H0 = run_simulations_trials_t_test_dist(
            num_trials = num_trials,
            Tsize = Tsize,
            true_mu_1 = true_mu_1_H0,
            true_mu_2 = true_mu_2,
            true_sigma = true_sigma,
            par_1 = par_1,
            par_2 = par_2,
            tp = tp,
            N_init = N_init,
            run_in = run_in,
            tpp = tpp)
    
    res_HA = run_simulations_trials_t_test_dist(
            num_trials = num_trials,
            Tsize = Tsize,
            true_mu_1 = true_mu_1_HA,
            true_mu_2 = true_mu_2,
            true_sigma = true_sigma,
            par_1 = par_1,
            par_2 = par_2,
            tp = tp,
            N_init = N_init,
            run_in = run_in,
            tpp = tpp)
    
    critical_value = percentile(res_H0[1], 90)
    power = count(x -> x > critical_value, res_HA[1]) / length(res_HA[1])
    ens = mean(res_HA[2])
    
    return power, ens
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



function draw_sample!(population_arm::Vector{Float64})
    if isempty(population_arm)
        return missing, population_arm
    end
    idx = rand(1:length(population_arm))
    sample = population_arm[idx]
    population_arm = deleteat!(population_arm, idx)
    return sample, population_arm
end

function run_randomization_unkv(Tsize::Int,  true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, N_init::Int, tp::Float64, population_init::Vector{Float64})

    population_y = copy(population_init)
    allocation_prob = 0.5
    
    # Preallocate arrays for results (avoiding DataFrame)
    result_size = Tsize  # patients per trial
    N_init = N_init
    
    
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
        if a == 1
            N1 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = draw_sample!(population_y)[1]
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
        allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
    else
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        p_allo_1 = 
        allocation_prob_this^(N_init/(2*Tsize))/
        (allocation_prob_this^((N_init)/(2*Tsize)) +   (1-allocation_prob_this)^((N_init)/(2*Tsize))) 
    
        p_allo_2 = 
        (1-allocation_prob_this)^((N_init)/(2*Tsize))/
        ((1-allocation_prob_this)^((N_init)/(2*Tsize)) +   allocation_prob_this^((N_init)/(2*Tsize))) 
    
    allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)
    
    end
    
    for i in (N_init+1):result_size
        # Generate assignment based on current probability
        a = rand() < allocation_prob_this ? 1 : 0
        
        # Process assignment and update values
        if a == 1
            N1 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = draw_sample!(population_y)[1]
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
        allocation_prob_vals[i] = allocation_prob_this
        Y_vals[i] = Y
        a_vals[i] = a
        
        allocation_prob_this = allocation_prob_next
        if tpp == 0
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            allocation_prob_this = (allocation_prob_this^tp)/((allocation_prob_this^tp) + (1-allocation_prob_this)^tp)
        else
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            p_allo_1 = 
            allocation_prob_this^(i/(2*Tsize))/
            (allocation_prob_this^((i)/(2*Tsize)) +   (1-allocation_prob_this)^((i)/(2*Tsize))) 
    
            p_allo_2 = 
            (1-allocation_prob_this)^((i)/(2*Tsize))/
            ((1-allocation_prob_this)^((i)/(2*Tsize)) +   allocation_prob_this^((i)/(2*Tsize))) 
    
    
            allocation_prob_this = p_allo_1^tp/(p_allo_1^tp + p_allo_2^tp)
        end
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


@everywhere function run_randomization_unkv_faster(Tsize::Int,  true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, N_init::Int, tp::Float64, population_init::Vector{Float64}, decreasing::Bool = false)

    population_y = copy(population_init)
    allocation_prob = 0.5
    
    # Preallocate arrays for results (avoiding DataFrame)
    result_size = Tsize  # patients per trial
    N_init = N_init
    
    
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
        if a == 1
            N1 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_2_Y, Y)
        end
        
        # Store results for initial assignments
        N1_vals[i] = N1
        N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y
        a_vals[i] = a
    end
    
    
    for i in (N_init+1):result_size
        upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
        upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
        
        samples1 = sample_scaled_inverse_chi2_method(upd_1_x.mu, upd_1_x.kappa, upd_1_x.nu, upd_1_x.sigsq, 1)[1]
        samples2 = sample_scaled_inverse_chi2_method(upd_2_x.mu, upd_2_x.kappa, upd_2_x.nu, upd_2_x.sigsq, 1)[1]

        if decreasing == true
            a = samples1 < samples2 ? 1 : 0
        else
            a = samples1 > samples2 ? 1 : 0
        end

        # Process assignment and update values
        if a == 1
            N1 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = draw_sample!(population_y)[1]
            push!(obs_group_2_Y, Y)
        end
        
        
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
        Y = Y_vals,
        a = a_vals
    )

    trial_results
end





function run_single_trial_all_tests_unkv_faster(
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
    original_U_HA = MannWhitneyUTest(y_values_HA[mask_group1_HA], y_values_HA[mask_group2_HA]).U
    original_Z_HA = (mean(y_values_HA[mask_group1_HA]) - mean(y_values_HA[mask_group2_HA]))/(sqrt(((true_sigma^2)/n1) + ((true_sigma^2)/n2)))


    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA, decreasing)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0]))/(sqrt(((true_sigma^2)/length(n1_rand)) + ((true_sigma^2)/length(n2_rand))))
    end

    if decreasing == true
        percentile_t = quantile(null_t_dist, alpha_level)
        res_pwr_rand_t = original_t_HA < percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, alpha_level)
        res_pwr_rand_U = original_U_HA < percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, alpha_level)
        res_pwr_rand_Z = original_Z_HA < percentile_Z ? 1 : 0
    else
        percentile_t = quantile(null_t_dist, 1 - alpha_level)
        res_pwr_rand_t = original_t_HA > percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, 1 - alpha_level)
        res_pwr_rand_U = original_U_HA > percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, 1 - alpha_level)
        res_pwr_rand_Z = original_Z_HA > percentile_Z ? 1 : 0
    end


    # Randomization Test for H0
    a_values_H0 = trial_data_H0.a
    y_values_H0 = trial_data_H0.Y
    mask_group1_H0 = a_values_H0 .== 1
    mask_group2_H0 = a_values_H0 .== 0
    n1 = sum(mask_group1_H0)
    n2 = sum(mask_group2_H0)
    original_t_H0 = EqualVarianceTTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).t
    original_U_H0 = MannWhitneyUTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).U
    original_Z_H0 = (mean(y_values_H0[mask_group1_H0]) - mean(y_values_H0[mask_group2_H0]))/(sqrt(((true_sigma^2)/n1) + ((true_sigma^2)/n2)))

    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0, decreasing)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0]))/(sqrt(((true_sigma^2)/length(n1_rand)) + ((true_sigma^2)/length(n2_rand))))
    end

    if decreasing == true
        percentile_t = quantile(null_t_dist, alpha_level)
        res_alpha_rand_t = original_t_H0 < percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, alpha_level)
        res_alpha_rand_U = original_U_H0 < percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, alpha_level)
        res_alpha_rand_Z = original_Z_H0 < percentile_Z ? 1 : 0
    else
        percentile_t = quantile(null_t_dist, 1 - alpha_level)
        res_alpha_rand_t = original_t_H0 > percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, 1 - alpha_level)
        res_alpha_rand_U = original_U_H0 > percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, 1 - alpha_level)
        res_alpha_rand_Z = original_Z_H0 > percentile_Z ? 1 : 0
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
        res_pwr_rand_U, res_alpha_rand_U,
        res_pwr_rand_Z,res_alpha_rand_Z,
        res_pwr_ttest, res_alpha_ttest, 
        allocation_prob_H0, allocation_prob_HA
    )
end

function run_multiple_trials_all_tests_dist(;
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
    tpp
)
    results = pmap(trial_id -> run_single_trial_all_tests_unkv(
        n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma, par_1, par_2, N_init, tp, alpha_level, run_in, tpp
    ), 1:n_trials)

    # Unpack results
    res_ens_H0             = [r[1] for r in results]
    res_ens_HA             = [r[2] for r in results]
    res_pwr_rand_t         = [r[3] for r in results]
    res_alpha_rand_t       = [r[4] for r in results]
    res_pwr_rand_U         = [r[5] for r in results]
    res_alpha_rand_U       = [r[6] for r in results]
    res_pwr_rand_Z         = [r[7] for r in results]
    res_alpha_rand_Z       = [r[8] for r in results]
    res_pwr_ttest          = [r[9] for r in results]
    res_alpha_ttest        = [r[10] for r in results]
    allocation_prob_H0     = [r[11] for r in results]
    allocation_prob_HA     = [r[12] for r in results]


    # Calculate summary statistics

    res_ens_H0 = mean(res_ens_H0)
    res_ens_HA = mean(res_ens_HA)
    
    pwr_rand_t = mean(res_pwr_rand_t)
    alpha_rand_t = mean(res_alpha_rand_t)

    pwr_rand_U = mean(res_pwr_rand_U)
    alpha_rand_U = mean(res_alpha_rand_U)

    pwr_rand_Z = mean(res_pwr_rand_Z)
    alpha_rand_Z = mean(res_alpha_rand_Z)

    pwr_ttest = mean(res_pwr_ttest)
    alpha_ttest = mean(res_alpha_ttest)

    allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo_test = count(x -> x > allo_critical_value, allocation_prob_HA) / n_trials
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






@everywhere function run_single_trial_all_tests_unkv_faster(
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
    original_U_HA = MannWhitneyUTest(y_values_HA[mask_group1_HA], y_values_HA[mask_group2_HA]).U
    original_Z_HA = (mean(y_values_HA[mask_group1_HA]) - mean(y_values_HA[mask_group2_HA]))/(sqrt(((true_sigma^2)/n1) + ((true_sigma^2)/n2)))


    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA, decreasing)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0]))/(sqrt(((true_sigma^2)/length(n1_rand)) + ((true_sigma^2)/length(n2_rand))))
    end

    if decreasing == true
        percentile_t = quantile(null_t_dist, alpha_level)
        res_pwr_rand_t = original_t_HA < percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, alpha_level)
        res_pwr_rand_U = original_U_HA < percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, alpha_level)
        res_pwr_rand_Z = original_Z_HA < percentile_Z ? 1 : 0
    else
        percentile_t = quantile(null_t_dist, 1 - alpha_level)
        res_pwr_rand_t = original_t_HA > percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, 1 - alpha_level)
        res_pwr_rand_U = original_U_HA > percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, 1 - alpha_level)
        res_pwr_rand_Z = original_Z_HA > percentile_Z ? 1 : 0
    end


    # Randomization Test for H0
    a_values_H0 = trial_data_H0.a
    y_values_H0 = trial_data_H0.Y
    mask_group1_H0 = a_values_H0 .== 1
    mask_group2_H0 = a_values_H0 .== 0
    n1 = sum(mask_group1_H0)
    n2 = sum(mask_group2_H0)
    original_t_H0 = EqualVarianceTTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).t
    original_U_H0 = MannWhitneyUTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).U
    original_Z_H0 = (mean(y_values_H0[mask_group1_H0]) - mean(y_values_H0[mask_group2_H0]))/(sqrt(((true_sigma^2)/n1) + ((true_sigma^2)/n2)))

    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0, decreasing)
        random_a = random_data.a
        random_y = random_data.Y
        n1_rand = random_y[random_a .== 1]
        n2_rand = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0]))/(sqrt(((true_sigma^2)/length(n1_rand)) + ((true_sigma^2)/length(n2_rand))))
    end

    if decreasing == true
        percentile_t = quantile(null_t_dist, alpha_level)
        res_alpha_rand_t = original_t_H0 < percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, alpha_level)
        res_alpha_rand_U = original_U_H0 < percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, alpha_level)
        res_alpha_rand_Z = original_Z_H0 < percentile_Z ? 1 : 0
    else
        percentile_t = quantile(null_t_dist, 1 - alpha_level)
        res_alpha_rand_t = original_t_H0 > percentile_t ? 1 : 0
        percentile_U = quantile(null_U_dist, 1 - alpha_level)
        res_alpha_rand_U = original_U_H0 > percentile_U ? 1 : 0
        percentile_Z = quantile(null_Z_dist, 1 - alpha_level)
        res_alpha_rand_Z = original_Z_H0 > percentile_Z ? 1 : 0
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
        res_pwr_rand_U, res_alpha_rand_U,
        res_pwr_rand_Z,res_alpha_rand_Z,
        res_pwr_ttest, res_alpha_ttest, 
        allocation_prob_H0, allocation_prob_HA
    )
end


@everywhere function run_multiple_trials_all_tests_dist_faster(;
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
        run_single_trial_all_tests_unkv_faster(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing
        )
    end

    # Unpack results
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

    # Summary stats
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

