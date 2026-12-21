################################################################################
# simulate_setup_ap_opt_robust.jl
# AP-test backend of the design search.
#
# Functions:
#   - _simulate_max_crit_core: trial phase over the scenarios, critical value =
#     maximum of the per-scenario H0 quantiles (internal)
#   - simulate_stats_max_crit: (avg_ens, min_power), legacy helper
#   - simulate_stats_robust:   (avg_ens, min_power, mcse_min_power), used by the drivers
#
# Scenarios: null centre u = 0 and u = ±k for each k in ks. Production passes
# ks = [k], i.e. three screening points (ks = [] at k = 0). The critical value
# is calibrated only at these points. The guarantee on [-k, k] comes from the
# certificate (certification.jl). MCSE(min_power) by two-sample bootstrap, only
# for the selected candidate (search calls use n_boot = 0). avg_ens is a count,
# the drivers divide by Tsize for p*.
################################################################################

# --- Shared helpers, formerly in simulate_setup_ap_opt.jl ---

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

# Welch-Satterthwaite approximation of P(mu1 > mu2) instead of quadrature
# (benchmark: supplement, tab:gl-vs-ws).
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

# Welford state for O(1) incremental posterior updates
@everywhere mutable struct PostState
    n::Int
    mean::Float64
    M2::Float64
end

@everywhere PostState() = PostState(0, 0.0, 0.0)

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


################################################################################
# NIG prior matching (needed only on the main process)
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
    # Floor at 0.5 avoids a = 0 (nu = 0, sigsq = NaN) for n = 1, where it acts
    # like ESS = 2 for the variance. No effect for n >= 2.
    a = max((n - 1) / 2.0, 0.5)
    b = var_true * a
    return NIGParams(m, V, a, b)
end


################################################################################
# Core trial function: AP test only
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

    # Block randomization of the first N_init patients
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

    # Allocation probability after the initial block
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

        # Compute the next allocation probability
        upd_1_x = _posterior_from_state(par_1_x, s1)
        upd_2_x = _posterior_from_state(par_2_x, s2)
        ap_logodds = _temper_logodds(logit_pgreater_NIX(upd_1_x, upd_2_x), tp, tpp, i, Tsize)
        if decreasing
            ap_logodds = -ap_logodds
        end
        allocation_prob_this = _logistic(ap_logodds)
    end

    # N1: patients allocated to arm 1
    return ap_logodds, N1
end


################################################################################
# Single trial with explicit seed
################################################################################

@everywhere function single_trial_ap_opt(
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int, decreasing::Bool,
    seed::Int
)
    rng = StableRNG(seed)
    return TS_trial_ap_only(;
        Tsize      = Tsize,
        true_mu_1  = true_mu_1,
        true_mu_2  = true_mu_2,
        true_sigma = true_sigma,
        par_1      = par_1,
        par_2      = par_2,
        tp         = tp,
        N_init     = N_init,
        run_in     = run_in,
        tpp        = tpp,
        decreasing = decreasing,
        rng        = rng,
    )
end


################################################################################
# Batches of trials per worker (less pmap overhead)
################################################################################

@everywhere function _run_trial_batch_ap(
    seeds::AbstractVector{<:Integer},
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int, run_in::Int,
    tpp::Int, decreasing::Bool
)
    nb   = length(seeds)
    res  = Vector{Float64}(undef, nb)
    res1 = Vector{Int}(undef, nb)

    @inbounds for j in 1:nb
        r, n1 = single_trial_ap_opt(
            Tsize, true_mu_1, true_mu_2, true_sigma,
            par_1, par_2, tp, N_init, run_in, tpp, decreasing,
            seeds[j]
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
# Worker function: bootstrap replicates of min_power
################################################################################

@everywhere function _boot_chunk(
    n_iter::Int,
    seed_base::Int,
    h0_data::Vector{Vector{Float64}},
    ha_data::Vector{Vector{Float64}},
    alpha_level::Float64,
    num_trials::Int,
    crit_method::String = "max",
    power_method::String = "min",
)
    n_scen = length(h0_data)
    out    = Vector{Float64}(undef, n_iter)
    crits  = Vector{Float64}(undef, n_scen)
    powers = Vector{Float64}(undef, n_scen)

    @inbounds for j in 1:n_iter
        # One stream per replicate (seed_base + j), so the MCSE does not depend
        # on how the replicates are split across workers.
        rng_b = MersenneTwister(seed_base + j)
        for i in 1:n_scen
            idx = rand(rng_b, 1:num_trials, num_trials)
            crits[i] = quantile(view(h0_data[i], idx), 1 - alpha_level)
        end
        crit_combined_b = crit_method == "mean" ? mean(crits) :
                          crit_method == "min"  ? minimum(crits) :
                          maximum(crits)
        for i in 1:n_scen
            idx    = rand(rng_b, 1:num_trials, num_trials)
            ha_vec = ha_data[i]
            cnt = 0
            for k in 1:num_trials
                if ha_vec[idx[k]] > crit_combined_b
                    cnt += 1
                end
            end
            powers[i] = cnt / num_trials
        end
        out[j] = power_method == "mean" ? mean(powers) : minimum(powers)
    end
    return out
end


################################################################################
# Trial phase over all scenarios (H0 and HA) in one pmap call, max-crit threshold
################################################################################

function _simulate_max_crit_core(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    crit_method::String = "max",
    power_method::String = "min",
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    # Convert Python inputs to native Julia types. Python objects in
    # par_1/par_2/tp would break pmap serialization on the workers (no
    # PythonCall there).
    mu_prior_tuned        = Float64(params[1])
    N_init_raw            = Float64(params[2])
    tp                    = Float64(params[3])
    treatment_prior_shift = Float64(treatment_prior_shift)
    alpha_level           = Float64(alpha_level)

    0.0 < alpha_level < 1.0 || throw(ArgumentError("alpha_level must lie in (0, 1)"))
    num_trials > 0 || throw(ArgumentError("num_trials must be positive"))

    m_prior_init = 0.0
    true_gap     = 0.5
    true_sigma   = 0.9
    # The Shiny viewer passes a smaller num_trials (H0/HA histograms).
    run_in       = clamp(run_in, 1, Tsize)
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

    # Null centres (outcome scale): 0 and ±k*σ for each k in ks (u in {0, ±k})
    ks_local = Float64[Float64(k) for k in ks]
    centers  = Float64[m_prior_init]
    for k in ks_local
        push!(centers, m_prior_init - k * sqrt(true_var))
        push!(centers, m_prior_init + k * sqrt(true_var))
    end
    n_scen = length(centers)
    # Seed bands inside an evaluation block (< 1e9): H0 at 1e7 + i*1e6 + t,
    # HA at 2e7 + i*1e6 + t, bootstrap replicates at 9.9e7 + b.
    @assert num_trials < 1_000_000 && n_scen <= 9 "seed bands need num_trials < 1e6 and at most 9 scenarios"

    nw = max(1, nworkers())
    bs = clamp(ceil(Int, num_trials / (4 * nw)), 1, 2000)

    tasks = Tuple{Int, Vector{Int}, Float64, Float64}[]
    for (i, c) in enumerate(centers)
        h0_seeds = collect((seed + i * 1_000_000 + 10_000_000) .+ (1:num_trials))
        ha_seeds = collect((seed + i * 1_000_000 + 20_000_000) .+ (1:num_trials))
        for batch in _make_batches(h0_seeds, bs)
            push!(tasks, (2i - 1, batch, c,            c))
        end
        for batch in _make_batches(ha_seeds, bs)
            push!(tasks, (2i,     batch, c - true_gap,  c))
        end
    end

    all_results = pmap(tasks) do (sid, batch_seeds, mu1, mu2)
        r, n1 = _run_trial_batch_ap(
            batch_seeds, Tsize, mu1, mu2, true_sigma,
            par_1, par_2, tp, N_init, run_in, tpp, decreasing
        )
        (sid, r, n1)
    end

    n_sids       = 2 * n_scen
    alloc_by_sid = Dict(i => Float64[] for i in 1:n_sids)
    n1_by_sid    = Dict(i => Int[]     for i in 1:n_sids)
    for (sid, r, n1) in all_results
        append!(alloc_by_sid[sid], r)
        append!(n1_by_sid[sid],   n1)
    end

    # Point estimates with the combined critical threshold
    # crit_method = "max"  → maximum over the screening centres (no interval guarantee)
    # crit_method = "mean" → less conservative, higher power
    # crit_method = "min"  → lowest threshold, maximum power, alpha inflation
    crits         = [quantile(alloc_by_sid[2i - 1], 1 - alpha_level) for i in 1:n_scen]
    crit_combined = crit_method == "mean" ? mean(crits) :
                    crit_method == "min"  ? minimum(crits) :
                    maximum(crits)

    powers   = Vector{Float64}(undef, n_scen)
    ens_vals = Vector{Float64}(undef, n_scen)
    for i in 1:n_scen
        powers[i]   = count(x -> x > crit_combined, alloc_by_sid[2i]) / num_trials
        ens_vals[i] = mean(n1_by_sid[2i])
    end
    # power_method = "min"  → conservative (the worst-case scenario determines the result)
    # power_method = "mean" → average across scenarios, higher effective power
    min_power = power_method == "mean" ? mean(powers) : minimum(powers)
    avg_ens   = mean(ens_vals)

    # n1_by_sid (per-trial N1 by scenario id) is the 11th value, for the p*
    # distribution in the Shiny wrapper. Callers that destructure the first
    # 10 values are unaffected.
    return avg_ens, min_power, alloc_by_sid, n_scen, alpha_level, num_trials,
           powers, centers, crit_combined, ens_vals, n1_by_sid
end


################################################################################
# Lightweight legacy helper: only (avg_ens, min_power), no bootstrap.
# The active AP optimization path uses simulate_stats_robust.
################################################################################

function simulate_stats_max_crit(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    crit_method::String = "max",
    power_method::String = "min",
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    avg_ens, min_power, _, _, _, _, _, _, _, _ = _simulate_max_crit_core(
        params; seed = seed,
        ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        crit_method = crit_method,
        power_method = power_method,
        Tsize = Tsize,
        run_in = run_in,
        alpha_level = alpha_level,
        num_trials = num_trials,
    )
    return avg_ens, min_power
end


################################################################################
# Full evaluation: avg_ens, min_power and its two-sample bootstrap MCSE.
################################################################################

function simulate_stats_robust(
    params;
    seed::Int = 1,
    n_boot::Int = 2000,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    crit_method::String = "max",
    power_method::String = "min",
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    avg_ens, min_power, alloc_by_sid, n_scen, alpha_level, num_trials, _, _, _, _ = _simulate_max_crit_core(
        params; seed = seed,
        ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        crit_method = crit_method,
        power_method = power_method,
        Tsize = Tsize,
        run_in = run_in,
        alpha_level = alpha_level,
        num_trials = num_trials,
    )

    # n_boot = 0 (search): no bootstrap. The drivers compute the MCSE once, for
    # the selected candidate with the same seed.
    n_boot <= 0 && return avg_ens, min_power, NaN

    # ── MCSE of min_power: bootstrap replicates spread over the workers ───
    h0_data = [alloc_by_sid[2i - 1] for i in 1:n_scen]
    ha_data = [alloc_by_sid[2i]     for i in 1:n_scen]

    nw_boot = max(1, nworkers())
    base    = n_boot ÷ nw_boot
    rest    = n_boot - base * nw_boot
    chunks  = [base + (w <= rest ? 1 : 0) for w in 1:nw_boot]
    chunks  = filter(>(0), chunks)
    starts  = cumsum([0; chunks[1:end-1]])
    @assert n_boot < 1_000_000 "bootstrap seed band needs n_boot < 1e6"

    boot_results = pmap(zip(starts, chunks)) do (start, n_iter)
        _boot_chunk(
            n_iter,
            seed + 99_000_000 + start,
            h0_data, ha_data, alpha_level, num_trials,
            crit_method, power_method,
        )
    end

    boot_min_powers = reduce(vcat, boot_results)
    mcse_min_power  = std(boot_min_powers)

    return avg_ens, min_power, mcse_min_power
end


################################################################################
# Per-scenario powers, centres and the combined critical value, for inspection
# and CSV output.
################################################################################

function compute_scenario_breakdown(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    crit_method::String = "max",
    power_method::String = "min",
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    avg_ens, min_power, _, _, _, _, powers, centers, crit_combined, ens_vals = _simulate_max_crit_core(
        params; seed = seed,
        ks = ks, prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
        treatment_prior_shift = treatment_prior_shift,
        crit_method = crit_method,
        power_method = power_method,
        Tsize = Tsize,
        run_in = run_in,
        alpha_level = alpha_level,
        num_trials = num_trials,
    )
    return avg_ens, min_power, powers, centers, crit_combined, ens_vals
end


################################################################################
# Alpha curve of a fixed design: critical value (1 - alpha quantile) of the H0
# distribution at u = 0 and the empirical alpha at u = ±k for each k in
# validation_ks (share of H0 statistics above crit_assumed). H0 only.
################################################################################

function compute_alpha_curve(
    params;
    seed::Int = 1,
    validation_ks = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = 0.0,
    alpha_level::Float64 = 0.025,
    num_trials::Int = 50000,
    Tsize::Int = 140,
    run_in::Int = 140,
)
    mu_prior_tuned        = Float64(params[1])
    N_init_raw            = Float64(params[2])
    tp                    = Float64(params[3])
    treatment_prior_shift = Float64(treatment_prior_shift)

    m_prior_init = 0.0
    true_sigma   = 0.9
    run_in       = clamp(run_in, 1, Tsize)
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

    # Outcome-scale centres: 0 first, then ±k*σ for each k > 0 in validation_ks.
    ks_local = Float64[Float64(k) for k in validation_ks]
    centers  = Float64[]
    push!(centers, m_prior_init)
    for k in ks_local
        if k > 0.0
            push!(centers, m_prior_init - k * sqrt(true_var))
            push!(centers, m_prior_init + k * sqrt(true_var))
        end
    end
    n_scen = length(centers)
    # Only H0 seed bands here (1e7 + i*1e6 + t), inside the 1e9 block.
    @assert num_trials < 1_000_000 && 10_000_000 + (n_scen + 1) * 1_000_000 <= 1_000_000_000 "H0 seed bands must stay inside the 1e9 evaluation block"

    nw = max(1, nworkers())
    bs = clamp(ceil(Int, num_trials / (4 * nw)), 1, 2000)

    # H0 only (mu1 = mu2 = c).
    tasks = Tuple{Int, Vector{Int}, Float64, Float64}[]
    for (i, c) in enumerate(centers)
        h0_seeds = collect((seed + i * 1_000_000 + 10_000_000) .+ (1:num_trials))
        for batch in _make_batches(h0_seeds, bs)
            push!(tasks, (i, batch, c, c))
        end
    end

    all_results = pmap(tasks) do (sid, batch_seeds, mu1, mu2)
        r, _ = _run_trial_batch_ap(
            batch_seeds, Tsize, mu1, mu2, true_sigma,
            par_1, par_2, tp, N_init, run_in, tpp, decreasing
        )
        (sid, r)
    end

    null_by_scen = Dict(i => Float64[] for i in 1:n_scen)
    for (sid, r) in all_results
        append!(null_by_scen[sid], r)
    end

    crit_assumed = quantile(null_by_scen[1], 1 - alpha_level)

    alphas = Vector{Float64}(undef, n_scen)
    for i in 1:n_scen
        alphas[i] = count(x -> x > crit_assumed, null_by_scen[i]) / num_trials
    end

    return crit_assumed, centers, alphas
end
