#
# functions_saa_vs_quadrature.jl
#
# Shared helpers of the quadrature and SAA benchmarks. Included by the scripts
# in experiments/ after the respective functions file.
#

using Distributions
using QuadGK
using FastGaussQuadrature
using Random
using Statistics
using StatsBase
using DataFrames
using HypothesisTests

# ============================================================================
# pgreater_NIX Backends
# ============================================================================

function pgreater_NIX_quadgk_ref(par1, par2)
    s1 = sqrt(par1.sigsq / par1.kappa)
    s2 = sqrt(par2.sigsq / par2.kappa)
    d1 = TDist(par1.nu)
    d2 = TDist(par2.nu)
    integrand = function (t)
        z = ((par1.mu - par2.mu) + s1 * t) / s2
        return cdf(d2, z) * pdf(d1, t)
    end
    val, _ = quadgk(integrand, -Inf, Inf; rtol = 1e-12, atol = 1e-14, maxevals = 10_000)
    return val
end

# quadgk as in functions_unkv_dist.jl (rtol=1e-4, ±3 sd)
function pgreater_NIX_quadgk_orig(par1, par2)
    f(x) = pnichisq_mu(x, par2) * dnichisq_mu(x, par1)
    m = par1.mu
    s = sqrt(par1.sigsq / par1.kappa + par2.sigsq / par2.kappa) + abs(par1.mu - par2.mu)
    val, _ = quadgk(f, m - 3 * s, m + 3 * s; rtol = 1e-4, maxevals = 100)
    return val
end

function pgreater_NIX_gl(par1, par2; n::Int = 4)
    s1 = sqrt(par1.sigsq / par1.kappa)
    s2 = sqrt(par2.sigsq / par2.kappa)
    d1 = TDist(par1.nu)
    d2 = TDist(par2.nu)
    u, w = gausslegendre(n)
    acc = 0.0
    @inbounds for i in eachindex(u, w)
        ui = u[i]; wi = w[i]
        theta = (pi / 2) * ui
        t = tan(theta)
        jac = (pi / 2) / cos(theta)^2
        z = ((par1.mu - par2.mu) + s1 * t) / s2
        acc += wi * cdf(d2, z) * pdf(d1, t) * jac
    end
    return acc
end

function pgreater_NIX_ws(par1, par2)
    s1sq = par1.sigsq / par1.kappa
    s2sq = par2.sigsq / par2.kappa
    var_sum = s1sq + s2sq
    nu = var_sum^2 / (s1sq^2 / par1.nu + s2sq^2 / par2.nu)
    return cdf(TDist(nu), (par1.mu - par2.mu) / sqrt(var_sum))
end

# ============================================================================
# SAA variants
# ============================================================================

@inline function _mu_dist(par)
    return LocationScale(par.mu, sqrt(par.sigsq / par.kappa), TDist(par.nu))
end

# Rao-Blackwell SAA: E[F_mu2(X)] for X ~ marginal(mu1). Returns (mean, se).
function pgreater_NIX_saa_rb(par1, par2; N::Int = 500, rng::AbstractRNG = Random.default_rng())
    d1 = _mu_dist(par1)
    d2 = _mu_dist(par2)
    m  = 0.0
    m2 = 0.0
    @inbounds for i in 1:N
        x = rand(rng, d1)
        y = cdf(d2, x)
        d  = y - m
        m += d / i
        m2 += d * (y - m)
    end
    s2 = N > 1 ? m2 / (N - 1) : 0.0
    se = sqrt(s2 / N)
    return m, se
end

# Direct SAA: two samples and an indicator. Returns (p, se).
function pgreater_NIX_saa_direct(par1, par2; N::Int = 5000, rng::AbstractRNG = Random.default_rng())
    d1 = _mu_dist(par1)
    d2 = _mu_dist(par2)
    cnt = 0
    @inbounds for _ in 1:N
        cnt += (rand(rng, d1) > rand(rng, d2))
    end
    p = cnt / N
    se = sqrt(max(p * (1 - p), 0.0) / N)
    return p, se
end

# ============================================================================
# Shared test infrastructure (identical in benchmark_gl_vs_ws and benchmark_pgreater_NIX_saa)
# ============================================================================

function build_test_posteriors(; seed::Int = 42)
    rng = MersenneTwister(seed)
    cases = Vector{Tuple{String, NamedTuple, NamedTuple}}()

    n_values = [2, 5, 10, 20]
    m_values = [-1.8, -0.9, 0.0, 0.9, 1.8]
    true_mu_1 = -0.5
    true_mu_0 = 0.0
    true_sigma = 0.9

    for n in n_values, m in m_values
        gpar1 = (V = 2,        a = (2 - 1) / 2,  m = m, b = 0.81 * ((2 - 1) / 2))
        gpar2 = (V = float(n), a = (n - 1) / 2,  m = m, b = 0.81 * ((n - 1) / 2))
        par1 = convert_gamma_to_chisq(gpar1)
        par2 = convert_gamma_to_chisq(gpar2)
        push!(cases, ("prior n=$n m=$m", par1, par2))

        y1 = rand(rng, Normal(true_mu_1, true_sigma), 70)
        y2 = rand(rng, Normal(true_mu_0, true_sigma), 70)
        upd1 = update_par_nichisq(y1, par1)
        upd2 = update_par_nichisq(y2, par2)
        push!(cases, ("late  n=$n m=$m", upd1, upd2))
    end
    return cases
end

function TS_trial_simulate_df_unkv_with_backend(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    tpp::Int = 0,
    decreasing::Bool = true,
    prob_fn,
    rng::AbstractRNG = Random.default_rng(),
)
    result_size = Tsize
    N1_vals = zeros(Int, result_size)
    N2_vals = zeros(Int, result_size)
    allocation_prob_vals = zeros(Float64, result_size)
    Y_vals = zeros(Float64, result_size)
    a_vals = zeros(Int, result_size)

    obs_group_1_Y = Float64[]; sizehint!(obs_group_1_Y, result_size)
    obs_group_2_Y = Float64[]; sizehint!(obs_group_2_Y, result_size)

    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    temper_prob = function (p::Float64, i_for_tpp::Int)
        p = clamp(p, 1e-5, 1 - 1e-5)
        if tpp == 0
            return (p^tp) / (p^tp + (1 - p)^tp)
        else
            pow = i_for_tpp / (2 * Tsize)
            p_allo_1 = p^pow / (p^pow + (1 - p)^pow)
            p_allo_2 = (1 - p)^pow / ((1 - p)^pow + p^pow)
            return p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
        end
    end

    N1, N2 = 0, 0
    assignments = shuffle(rng, vcat(fill(0, N_init ÷ 2), fill(1, N_init ÷ 2)))

    for (i, a) in enumerate(assignments)
        if a == 1
            N1 += 1
            Y = rand(rng, Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(rng, Normal(true_mu_2, true_sigma))
            push!(obs_group_2_Y, Y)
        end
        N1_vals[i] = N1; N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y; a_vals[i] = a
    end

    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)

    p_this = prob_fn(upd_1_x, upd_2_x)
    p_this = temper_prob(p_this, N_init)
    if decreasing
        p_this = 1 - p_this
    end

    for i in (N_init + 1):result_size
        a = rand(rng) < p_this ? 1 : 0
        if a == 1
            N1 += 1
            Y = rand(rng, Normal(true_mu_1, true_sigma))
            push!(obs_group_1_Y, Y)
        else
            N2 += 1
            Y = rand(rng, Normal(true_mu_2, true_sigma))
            push!(obs_group_2_Y, Y)
        end

        upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
        upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
        p_next = prob_fn(upd_1_x, upd_2_x)
        p_next = temper_prob(p_next, i)
        if decreasing
            p_next = 1 - p_next
        end

        N1_vals[i] = N1; N2_vals[i] = N2
        allocation_prob_vals[i] = p_next
        Y_vals[i] = Y; a_vals[i] = a
        p_this = p_next
    end

    return (N1 = N1_vals, N2 = N2_vals, allocation_prob = allocation_prob_vals,
            Y = Y_vals, a = a_vals)
end

function run_serial_scenario(prob_fn; n_trials::Int, master_seed::Int,
                             Tsize, true_mu_1, true_mu_2, true_sigma,
                             par_1, par_2, N_init, tp, tpp, decreasing)
    paths = Vector{Vector{Float64}}(undef, n_trials)
    final_N1 = zeros(Int, n_trials)

    elapsed = @elapsed for k in 1:n_trials
        rng = MersenneTwister(master_seed + k)
        out = TS_trial_simulate_df_unkv_with_backend(
            Tsize = Tsize,
            true_mu_1 = true_mu_1, true_mu_2 = true_mu_2, true_sigma = true_sigma,
            par_1 = par_1, par_2 = par_2,
            tp = tp, N_init = N_init,
            tpp = tpp, decreasing = decreasing,
            prob_fn = prob_fn, rng = rng,
        )
        paths[k] = out.allocation_prob
        final_N1[k] = out.N1[end]
    end

    return (elapsed = elapsed, paths = paths, final_N1 = final_N1)
end

# ============================================================================
# Full-pipeline v1/v2 helper functions (from benchmark_full_pipeline_pgreater_NIX)
# ============================================================================

@inline function _sample_mu_marginal(par)
    return par.mu + sqrt(par.sigsq / par.kappa) * rand(TDist(par.nu))
end

mutable struct PostState
    n::Int
    mean::Float64
    M2::Float64
end
PostState() = PostState(0, 0.0, 0.0)

@inline function update_state!(s::PostState, y::Float64)
    s.n += 1
    delta = y - s.mean
    s.mean += delta / s.n
    s.M2 += delta * (y - s.mean)
    return s
end

@inline function _posterior_from_state(prior, s::PostState)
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

@inline function _tstat_equal_var(y1::AbstractVector{<:Real}, y2::AbstractVector{<:Real})
    n1 = length(y1); n2 = length(y2)
    m1 = mean(y1); m2 = mean(y2)
    v1 = var(y1); v2 = var(y2)
    sp = sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    return (m1 - m2) / (sp * sqrt(1 / n1 + 1 / n2))
end

@inline function _ustat(y1::AbstractVector{<:Real}, y2::AbstractVector{<:Real})
    n1 = length(y1)
    combined = vcat(y1, y2)
    ranks = tiedrank(combined)
    R1 = sum(@view ranks[1:n1])
    return R1 - n1 * (n1 + 1) / 2
end

@inline function _zstat_known_sigma(y1::AbstractVector{<:Real},
                                    y2::AbstractVector{<:Real}, true_sigma::Real)
    n1 = length(y1); n2 = length(y2)
    return (mean(y1) - mean(y2)) / sqrt(true_sigma^2 / n1 + true_sigma^2 / n2)
end

function _split_by_a(y::AbstractVector{<:Real}, a::AbstractVector{<:Integer})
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

function TS_trial_simulate_df_unkv_pf(;
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int, tpp::Int = 0, decreasing = true,
    prob_fn::Function,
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

    obs_group_1_Y = Vector{Float64}(undef, 0); sizehint!(obs_group_1_Y, result_size)
    obs_group_2_Y = Vector{Float64}(undef, 0); sizehint!(obs_group_2_Y, result_size)

    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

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
        N1_vals[i] = N1; N2_vals[i] = N2
        allocation_prob_vals[i] = 0.5
        Y_vals[i] = Y; a_vals[i] = a
    end

    upd_1_x = update_par_nichisq(obs_group_1_Y, par_1_x)
    upd_2_x = update_par_nichisq(obs_group_2_Y, par_2_x)
    allocation_prob_this = prob_fn(upd_1_x, upd_2_x)
    if tpp == 0
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        allocation_prob_this = (allocation_prob_this^tp) /
            ((allocation_prob_this^tp) + (1 - allocation_prob_this)^tp)
    else
        allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
        p_allo_1 = allocation_prob_this^(N_init / (2 * Tsize)) /
            (allocation_prob_this^((N_init) / (2 * Tsize)) +
             (1 - allocation_prob_this)^((N_init) / (2 * Tsize)))
        p_allo_2 = (1 - allocation_prob_this)^((N_init) / (2 * Tsize)) /
            ((1 - allocation_prob_this)^((N_init) / (2 * Tsize)) +
             allocation_prob_this^((N_init) / (2 * Tsize)))
        allocation_prob_this = p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
    end
    if decreasing == true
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
        allocation_prob_next = prob_fn(upd_1_x, upd_2_x)
        if decreasing == true
            allocation_prob_next = 1 - allocation_prob_next
        end

        N1_vals[i] = N1; N2_vals[i] = N2
        mu01_vals[i] = upd_1_x.mu; kappa01_vals[i] = upd_1_x.kappa
        nu01_vals[i] = upd_1_x.nu; sigsq01_vals[i] = upd_1_x.sigsq
        mu02_vals[i] = upd_2_x.mu; kappa02_vals[i] = upd_2_x.kappa
        nu02_vals[i] = upd_2_x.nu; sigsq02_vals[i] = upd_2_x.sigsq
        allocation_prob_vals[i] = allocation_prob_this
        Y_vals[i] = Y; a_vals[i] = a

        allocation_prob_this = allocation_prob_next
        if tpp == 0
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            allocation_prob_this = (allocation_prob_this^tp) /
                ((allocation_prob_this^tp) + (1 - allocation_prob_this)^tp)
        else
            allocation_prob_this = clamp(allocation_prob_this, 1e-5, 1 - 1e-5)
            p_allo_1 = allocation_prob_this^(i / (2 * Tsize)) /
                (allocation_prob_this^((i) / (2 * Tsize)) +
                 (1 - allocation_prob_this)^((i) / (2 * Tsize)))
            p_allo_2 = (1 - allocation_prob_this)^((i) / (2 * Tsize)) /
                ((1 - allocation_prob_this)^((i) / (2 * Tsize)) +
                 allocation_prob_this^((i) / (2 * Tsize)))
            allocation_prob_this = p_allo_1^tp / (p_allo_1^tp + p_allo_2^tp)
        end
    end

    return DataFrame(
        N1 = N1_vals, N2 = N2_vals,
        mu01 = mu01_vals, kappa01 = kappa01_vals, nu01 = nu01_vals, sigsq01 = sigsq01_vals,
        mu02 = mu02_vals, kappa02 = kappa02_vals, nu02 = nu02_vals, sigsq02 = sigsq02_vals,
        allocation_prob_this = allocation_prob_vals,
        Y = Y_vals, a = a_vals,
    )
end

function run_single_trial_all_tests_unkv_faster_pf(
    n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
    par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing, prob_fn,
)
    null_t_dist = Vector{Float64}(undef, n_randomizations)
    null_U_dist = Vector{Float64}(undef, n_randomizations)
    null_Z_dist = Vector{Float64}(undef, n_randomizations)

    trial_data_HA = TS_trial_simulate_df_unkv_pf(
        Tsize = Tsize,
        true_mu_1 = true_mu_1, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1, par_2 = par_2,
        tp = tp, N_init = N_init, run_in = run_in, tpp = tpp,
        decreasing = decreasing, prob_fn = prob_fn,
    )
    trial_data_H0 = TS_trial_simulate_df_unkv_pf(
        Tsize = Tsize,
        true_mu_1 = true_mu_0, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1, par_2 = par_2,
        tp = tp, N_init = N_init, run_in = run_in, tpp = tpp,
        decreasing = decreasing, prob_fn = prob_fn,
    )

    a_values_HA = trial_data_HA.a
    y_values_HA = trial_data_HA.Y
    mask_group1_HA = a_values_HA .== 1
    mask_group2_HA = a_values_HA .== 0
    n1 = sum(mask_group1_HA); n2 = sum(mask_group2_HA)
    original_t_HA = EqualVarianceTTest(y_values_HA[mask_group1_HA], y_values_HA[mask_group2_HA]).t
    original_U_HA = MannWhitneyUTest(y_values_HA[mask_group1_HA], y_values_HA[mask_group2_HA]).U
    original_Z_HA = (mean(y_values_HA[mask_group1_HA]) - mean(y_values_HA[mask_group2_HA])) /
        sqrt(((true_sigma^2) / n1) + ((true_sigma^2) / n2))

    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA, decreasing)
        random_a = random_data.a; random_y = random_data.Y
        n1_r = random_y[random_a .== 1]; n2_r = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0])) /
            sqrt(((true_sigma^2) / length(n1_r)) + ((true_sigma^2) / length(n2_r)))
    end

    if decreasing == true
        res_pwr_rand_t = original_t_HA < quantile(null_t_dist, alpha_level) ? 1 : 0
        res_pwr_rand_U = original_U_HA < quantile(null_U_dist, alpha_level) ? 1 : 0
        res_pwr_rand_Z = original_Z_HA < quantile(null_Z_dist, alpha_level) ? 1 : 0
    else
        res_pwr_rand_t = original_t_HA > quantile(null_t_dist, 1 - alpha_level) ? 1 : 0
        res_pwr_rand_U = original_U_HA > quantile(null_U_dist, 1 - alpha_level) ? 1 : 0
        res_pwr_rand_Z = original_Z_HA > quantile(null_Z_dist, 1 - alpha_level) ? 1 : 0
    end

    a_values_H0 = trial_data_H0.a
    y_values_H0 = trial_data_H0.Y
    mask_group1_H0 = a_values_H0 .== 1
    mask_group2_H0 = a_values_H0 .== 0
    n1 = sum(mask_group1_H0); n2 = sum(mask_group2_H0)
    original_t_H0 = EqualVarianceTTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).t
    original_U_H0 = MannWhitneyUTest(y_values_H0[mask_group1_H0], y_values_H0[mask_group2_H0]).U
    original_Z_H0 = (mean(y_values_H0[mask_group1_H0]) - mean(y_values_H0[mask_group2_H0])) /
        sqrt(((true_sigma^2) / n1) + ((true_sigma^2) / n2))

    for i in 1:n_randomizations
        random_data = run_randomization_unkv_faster(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0, decreasing)
        random_a = random_data.a; random_y = random_data.Y
        n1_r = random_y[random_a .== 1]; n2_r = random_y[random_a .== 0]
        null_t_dist[i] = EqualVarianceTTest(random_y[random_a .== 1], random_y[random_a .== 0]).t
        null_U_dist[i] = MannWhitneyUTest(random_y[random_a .== 1], random_y[random_a .== 0]).U
        null_Z_dist[i] = (mean(random_y[random_a .== 1]) - mean(random_y[random_a .== 0])) /
            sqrt(((true_sigma^2) / length(n1_r)) + ((true_sigma^2) / length(n2_r)))
    end

    if decreasing == true
        res_alpha_rand_t = original_t_H0 < quantile(null_t_dist, alpha_level) ? 1 : 0
        res_alpha_rand_U = original_U_H0 < quantile(null_U_dist, alpha_level) ? 1 : 0
        res_alpha_rand_Z = original_Z_H0 < quantile(null_Z_dist, alpha_level) ? 1 : 0
    else
        res_alpha_rand_t = original_t_H0 > quantile(null_t_dist, 1 - alpha_level) ? 1 : 0
        res_alpha_rand_U = original_U_H0 > quantile(null_U_dist, 1 - alpha_level) ? 1 : 0
        res_alpha_rand_Z = original_Z_H0 > quantile(null_Z_dist, 1 - alpha_level) ? 1 : 0
    end

    test_df_H0 = DataFrame(trial_data_H0)
    _, crit_H0 = get_df_and_critical_value(test_df_H0, alpha_level, decreasing)
    res_alpha_ttest = t_test(test_df_H0, crit_H0, decreasing)

    test_df_HA = DataFrame(trial_data_HA)
    _, crit_HA = get_df_and_critical_value(test_df_HA, alpha_level, decreasing)
    res_pwr_ttest = t_test(test_df_HA, crit_HA, decreasing)

    allocation_prob_H0 = sum(trial_data_H0.allocation_prob_this[run_in:end])
    allocation_prob_HA = sum(trial_data_HA.allocation_prob_this[run_in:end])
    ens_H0 = maximum(trial_data_H0.N1)
    ens_HA = maximum(trial_data_HA.N1)

    return (
        ens_H0, ens_HA,
        res_pwr_rand_t, res_alpha_rand_t,
        res_pwr_rand_U, res_alpha_rand_U,
        res_pwr_rand_Z, res_alpha_rand_Z,
        res_pwr_ttest, res_alpha_ttest,
        allocation_prob_H0, allocation_prob_HA,
    )
end

function run_multiple_trials_all_tests_serial_pf(;
    n_trials::Int, n_randomizations::Int, Tsize, true_mu_1, true_mu_0, true_sigma,
    par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing,
    seed::Union{Nothing, Int} = nothing, prob_fn::Function,
)
    results = map(1:n_trials) do trial_id
        if seed !== nothing
            Random.seed!(seed + trial_id)
        else
            Random.seed!()
        end
        run_single_trial_all_tests_unkv_faster_pf(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing, prob_fn,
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

    allo_critical = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo   = count(x -> x > allo_critical, allocation_prob_HA) / n_trials
    alpha_allo = count(x -> x > allo_critical, allocation_prob_H0) / n_trials

    return (
        ens_H0       = mean(res_ens_H0),
        ens_HA       = mean(res_ens_HA),
        pwr_rand_t   = mean(res_pwr_rand_t),
        alpha_rand_t = mean(res_alpha_rand_t),
        pwr_rand_U   = mean(res_pwr_rand_U),
        alpha_rand_U = mean(res_alpha_rand_U),
        pwr_rand_Z   = mean(res_pwr_rand_Z),
        alpha_rand_Z = mean(res_alpha_rand_Z),
        pwr_ttest    = mean(res_pwr_ttest),
        alpha_ttest  = mean(res_alpha_ttest),
        pwr_allo     = pwr_allo,
        alpha_allo   = alpha_allo,
    )
end

function run_randomization_unkv_v2(Tsize::Int, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple, N_init::Int, tp::Float64,
    population_init::Vector{Float64}, decreasing::Bool = false,
)
    pop = copy(population_init)
    shuffle!(pop)
    pop_idx = 1

    par_1_x = convert_gamma_to_chisq(par_1)
    par_2_x = convert_gamma_to_chisq(par_2)

    Y_vals = zeros(Float64, Tsize)
    a_vals = zeros(Int, Tsize)

    s1 = PostState()
    s2 = PostState()

    assignments = block_randomization(N_init)

    @inbounds for (i, a) in enumerate(assignments)
        Y = pop[pop_idx]; pop_idx += 1
        if a == 1
            update_state!(s1, Y)
        else
            update_state!(s2, Y)
        end
        Y_vals[i] = Y
        a_vals[i] = a
    end

    @inbounds for i in (N_init + 1):Tsize
        upd_1 = _posterior_from_state(par_1_x, s1)
        upd_2 = _posterior_from_state(par_2_x, s2)

        sample1 = _sample_mu_marginal(upd_1)
        sample2 = _sample_mu_marginal(upd_2)

        a = decreasing ? (sample1 < sample2 ? 1 : 0) :
                          (sample1 > sample2 ? 1 : 0)

        Y = pop[pop_idx]; pop_idx += 1
        if a == 1
            update_state!(s1, Y)
        else
            update_state!(s2, Y)
        end
        Y_vals[i] = Y
        a_vals[i] = a
    end

    return (a = a_vals, Y = Y_vals)
end

function run_single_trial_all_tests_unkv_faster_pf_v2(
    n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
    par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing, prob_fn,
)
    null_t_dist = Vector{Float64}(undef, n_randomizations)
    null_U_dist = Vector{Float64}(undef, n_randomizations)
    null_Z_dist = Vector{Float64}(undef, n_randomizations)

    trial_data_HA = TS_trial_simulate_df_unkv_pf(
        Tsize = Tsize,
        true_mu_1 = true_mu_1, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1, par_2 = par_2,
        tp = tp, N_init = N_init, run_in = run_in, tpp = tpp,
        decreasing = decreasing, prob_fn = prob_fn,
    )
    trial_data_H0 = TS_trial_simulate_df_unkv_pf(
        Tsize = Tsize,
        true_mu_1 = true_mu_0, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1, par_2 = par_2,
        tp = tp, N_init = N_init, run_in = run_in, tpp = tpp,
        decreasing = decreasing, prob_fn = prob_fn,
    )

    y1_HA, y2_HA = _split_by_a(trial_data_HA.Y, trial_data_HA.a)
    original_t_HA = _tstat_equal_var(y1_HA, y2_HA)
    original_U_HA = _ustat(y1_HA, y2_HA)
    original_Z_HA = _zstat_known_sigma(y1_HA, y2_HA, true_sigma)

    y_values_HA = trial_data_HA.Y
    @inbounds for i in 1:n_randomizations
        random_data = run_randomization_unkv_v2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_HA, decreasing)
        y1_r, y2_r = _split_by_a(random_data.Y, random_data.a)
        null_t_dist[i] = _tstat_equal_var(y1_r, y2_r)
        null_U_dist[i] = _ustat(y1_r, y2_r)
        null_Z_dist[i] = _zstat_known_sigma(y1_r, y2_r, true_sigma)
    end

    if decreasing == true
        res_pwr_rand_t = original_t_HA < quantile(null_t_dist, alpha_level) ? 1 : 0
        res_pwr_rand_U = original_U_HA < quantile(null_U_dist, alpha_level) ? 1 : 0
        res_pwr_rand_Z = original_Z_HA < quantile(null_Z_dist, alpha_level) ? 1 : 0
    else
        res_pwr_rand_t = original_t_HA > quantile(null_t_dist, 1 - alpha_level) ? 1 : 0
        res_pwr_rand_U = original_U_HA > quantile(null_U_dist, 1 - alpha_level) ? 1 : 0
        res_pwr_rand_Z = original_Z_HA > quantile(null_Z_dist, 1 - alpha_level) ? 1 : 0
    end

    y1_H0, y2_H0 = _split_by_a(trial_data_H0.Y, trial_data_H0.a)
    original_t_H0 = _tstat_equal_var(y1_H0, y2_H0)
    original_U_H0 = _ustat(y1_H0, y2_H0)
    original_Z_H0 = _zstat_known_sigma(y1_H0, y2_H0, true_sigma)

    y_values_H0 = trial_data_H0.Y
    @inbounds for i in 1:n_randomizations
        random_data = run_randomization_unkv_v2(Tsize, true_sigma, par_1, par_2, N_init, tp, y_values_H0, decreasing)
        y1_r, y2_r = _split_by_a(random_data.Y, random_data.a)
        null_t_dist[i] = _tstat_equal_var(y1_r, y2_r)
        null_U_dist[i] = _ustat(y1_r, y2_r)
        null_Z_dist[i] = _zstat_known_sigma(y1_r, y2_r, true_sigma)
    end

    if decreasing == true
        res_alpha_rand_t = original_t_H0 < quantile(null_t_dist, alpha_level) ? 1 : 0
        res_alpha_rand_U = original_U_H0 < quantile(null_U_dist, alpha_level) ? 1 : 0
        res_alpha_rand_Z = original_Z_H0 < quantile(null_Z_dist, alpha_level) ? 1 : 0
    else
        res_alpha_rand_t = original_t_H0 > quantile(null_t_dist, 1 - alpha_level) ? 1 : 0
        res_alpha_rand_U = original_U_H0 > quantile(null_U_dist, 1 - alpha_level) ? 1 : 0
        res_alpha_rand_Z = original_Z_H0 > quantile(null_Z_dist, 1 - alpha_level) ? 1 : 0
    end

    test_df_H0 = DataFrame(trial_data_H0)
    _, crit_H0 = get_df_and_critical_value(test_df_H0, alpha_level, decreasing)
    res_alpha_ttest = t_test(test_df_H0, crit_H0, decreasing)
    test_df_HA = DataFrame(trial_data_HA)
    _, crit_HA = get_df_and_critical_value(test_df_HA, alpha_level, decreasing)
    res_pwr_ttest = t_test(test_df_HA, crit_HA, decreasing)

    allocation_prob_H0 = sum(trial_data_H0.allocation_prob_this[run_in:end])
    allocation_prob_HA = sum(trial_data_HA.allocation_prob_this[run_in:end])
    ens_H0 = maximum(trial_data_H0.N1)
    ens_HA = maximum(trial_data_HA.N1)

    return (
        ens_H0, ens_HA,
        res_pwr_rand_t, res_alpha_rand_t,
        res_pwr_rand_U, res_alpha_rand_U,
        res_pwr_rand_Z, res_alpha_rand_Z,
        res_pwr_ttest, res_alpha_ttest,
        allocation_prob_H0, allocation_prob_HA,
    )
end

function run_multiple_trials_all_tests_serial_pf_v2(;
    n_trials::Int, n_randomizations::Int, Tsize, true_mu_1, true_mu_0, true_sigma,
    par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing,
    seed::Union{Nothing, Int} = nothing, prob_fn::Function,
)
    results = map(1:n_trials) do trial_id
        if seed !== nothing
            Random.seed!(seed + trial_id)
        else
            Random.seed!()
        end
        run_single_trial_all_tests_unkv_faster_pf_v2(
            n_randomizations, Tsize, true_mu_1, true_mu_0, true_sigma,
            par_1, par_2, N_init, tp, alpha_level, run_in, tpp, decreasing, prob_fn,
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

    allo_critical = quantile(allocation_prob_H0, 1 - alpha_level)
    pwr_allo   = count(x -> x > allo_critical, allocation_prob_HA) / n_trials
    alpha_allo = count(x -> x > allo_critical, allocation_prob_H0) / n_trials

    return (
        ens_H0       = mean(res_ens_H0),
        ens_HA       = mean(res_ens_HA),
        pwr_rand_t   = mean(res_pwr_rand_t),
        alpha_rand_t = mean(res_alpha_rand_t),
        pwr_rand_U   = mean(res_pwr_rand_U),
        alpha_rand_U = mean(res_alpha_rand_U),
        pwr_rand_Z   = mean(res_pwr_rand_Z),
        alpha_rand_Z = mean(res_alpha_rand_Z),
        pwr_ttest    = mean(res_pwr_ttest),
        alpha_ttest  = mean(res_alpha_ttest),
        pwr_allo     = pwr_allo,
        alpha_allo   = alpha_allo,
    )
end
