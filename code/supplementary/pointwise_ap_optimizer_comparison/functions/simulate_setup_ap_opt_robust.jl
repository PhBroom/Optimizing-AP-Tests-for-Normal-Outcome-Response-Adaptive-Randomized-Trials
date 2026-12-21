################################################################################
# simulate_setup_ap_opt_robust.jl
# Robust variant of the AP-test backend.
#
# Funktionen:
#   - _simulate_max_crit_core: trial phase (5 scenarios + maximum critical value), internal helper
#   - simulate_stats_max_crit: only (avg_ens, min_power) — lightweight helper
#   - simulate_stats_robust:   (avg_ens, min_power, mcse_min_power) — for the
#     design-specific evaluation of every optimization candidate
#
# Five scenarios: assumed true scenario (m_prior_init=0) + ±0.1σ + ±0.2σ.
# Critical threshold = max over all 5 Center → alpha control uniform.
# MCSE(min_power) via paired bootstrap (n_boot=2000), in parallel across the Worker.
################################################################################

# --- Inlined from former simulate_setup_ap_opt.jl (shared helpers; the unused legacy simulate_stats entry was dropped). ---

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
# helper functions (on all workers needed)
################################################################################

@everywhere function convert_gamma_to_chisq(gpar)
    return (
        mu    = gpar.m,
        kappa = gpar.V,
        nu    = 2 * gpar.a,
        sigsq = gpar.b / gpar.a,
    )
end

# Welch-Satterthwaite approximation for P(mu1 > mu2)
# Replaces GL quadrature (~28x faster, max abs. error ~0.0015)
@everywhere function pgreater_NIX(par1, par2; n::Int = 4)
    s1sq    = par1.sigsq / par1.kappa
    s2sq    = par2.sigsq / par2.kappa
    var_sum = s1sq + s2sq
    nu      = var_sum^2 / (s1sq^2 / par1.nu + s2sq^2 / par2.nu)
    return cdf(TDist(nu), (par1.mu - par2.mu) / sqrt(var_sum))
end

# Welford state for inkrementelle O(1) posterior updates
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
    # Floor at 0.5 prevents a=0 (and so that nu=0, sigsq=NaN) for n=1.
    # Unchanged for n >= 2; n=1 effectively corresponds to ESS=2 for variance information.
    a = max((n - 1) / 2.0, 0.5)
    b = var_true * a
    return NIGParams(m, V, a, b)
end


################################################################################
# core trial function: AP-Test only, no DataFrame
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
    p = pgreater_NIX(upd_1_x, upd_2_x)

    if tpp == 0
        p = clamp(p, 1e-5, 1 - 1e-5)
        p = (p^tp) / (p^tp + (1 - p)^tp)
    else
        p   = clamp(p, 1e-5, 1 - 1e-5)
        pow = N_init / (2.0 * Tsize)
        p1  = p^pow / (p^pow + (1 - p)^pow)
        p2  = (1 - p)^pow / ((1 - p)^pow + p^pow)
        p   = p1^tp / (p1^tp + p2^tp)
    end
    if decreasing
        p = 1 - p
    end
    allocation_prob_this = p

    # AP_T^next-Statistik (Paper, Supplement): transformierte Allokations-
    # probability pi^c_{T+1,1} for hypothetical patient T+1,
    # computes from the Posterior after ALLEN T Outcomes = final
    # `allocation_prob_this` after the loop. The run_in parameter is
    # absent from this statistic by definition.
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
        p = pgreater_NIX(upd_1_x, upd_2_x)

        if tpp == 0
            p = clamp(p, 1e-5, 1 - 1e-5)
            p = (p^tp) / (p^tp + (1 - p)^tp)
        else
            p   = clamp(p, 1e-5, 1 - 1e-5)
            pow = i / (2.0 * Tsize)
            p1  = p^pow / (p^pow + (1 - p)^pow)
            p2  = (1 - p)^pow / ((1 - p)^pow + p^pow)
            p   = p1^tp / (p1^tp + p2^tp)
        end
        if decreasing
            p = 1 - p
        end
        allocation_prob_this = p
    end

    # N1 is monotonically increasing; last value = maximum
    return allocation_prob_this, N1
end


################################################################################
# Single Trial mit explizitem Seed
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
# Batch-Verarbeitung auf Workers (reduziert pmap-Overhead)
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
# Top level: all 8 scenarios (4 centers × H0/HA) in a single pmap call
# Eliminates the 7 worker idle gaps caused by sequential pmap calls.
################################################################################



################################################################################
# Worker function for Paired-Bootstrap-Chunks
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
    rng_b  = MersenneTwister(seed_base)
    out    = Vector{Float64}(undef, n_iter)
    crits  = Vector{Float64}(undef, n_scen)
    powers = Vector{Float64}(undef, n_scen)

    @inbounds for j in 1:n_iter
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
# Shared trial-phase helper (5 scenarios, max-crit threshold)
################################################################################

function _simulate_max_crit_core(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = -0.5,
    crit_method::String = "max",
    power_method::String = "min",
    Tsize::Int = 140,
    run_in::Int = 140,
    alpha_level::Real = 0.025,
    num_trials::Int = 50000,
)
    # Explizite Konversion von Python-Inputs zu nativen Julia-Typen.
    # Otherwise Py objects enter par_1/par_2/tp and break pmap serialization
    # on the Workers (no PythonCall loaded).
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
    # num_trials is now an optional kwarg (default 50,000 = optimization run).
    # The Explore viewer passes a smaller value here (H0/H1 histograms).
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

    # Scenarios: assumed scenario (0) + ±k*σ for each k in ks
    ks_local = Float64[Float64(k) for k in ks]
    centers  = Float64[m_prior_init]
    for k in ks_local
        push!(centers, m_prior_init - k * sqrt(true_var))
        push!(centers, m_prior_init + k * sqrt(true_var))
    end
    n_scen = length(centers)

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
    # crit_method = "max"  → conservative (uniform alpha control)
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

    # Append n1_by_sid (per-trial sample sizes by SID) as the 11th value so that
    # the app wrapper can plot the p* distribution. Existing callers
    # destructure only the first 10 values; Julia ignores additional values.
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
    treatment_prior_shift::Real = -0.5,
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
# Full robust evaluation with design-specific paired-bootstrap MCSE.
################################################################################

function simulate_stats_robust(
    params;
    seed::Int = 1,
    n_boot::Int = 2000,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = -0.5,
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

    # ── MCSE for min_power via paralleler paired bootstrap ─────────────────
    h0_data = [alloc_by_sid[2i - 1] for i in 1:n_scen]
    ha_data = [alloc_by_sid[2i]     for i in 1:n_scen]

    nw_boot = max(1, nworkers())
    base    = n_boot ÷ nw_boot
    rest    = n_boot - base * nw_boot
    chunks  = [base + (w <= rest ? 1 : 0) for w in 1:nw_boot]
    chunks  = filter(>(0), chunks)

    boot_results = pmap(enumerate(chunks)) do (w, n_iter)
        _boot_chunk(
            n_iter,
            seed + 99_000_000 + w * 1_000_000,
            h0_data, ha_data, alpha_level, num_trials,
            crit_method, power_method,
        )
    end

    boot_min_powers = reduce(vcat, boot_results)
    mcse_min_power  = std(boot_min_powers)

    return avg_ens, min_power, mcse_min_power
end


################################################################################
# Detailed breakdown: returns per-scenario powers, centers, and crit_combined
# after the final re-evaluation to show how power
# over the scenarios verteilt is (Inspektion / CSV-Output).
################################################################################

function compute_scenario_breakdown(
    params;
    seed::Int = 1,
    ks = [0.1, 0.2],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = -0.5,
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
# Alpha validation for klassische Hyperopt-Optimierung.
# Computes:
#   - Kritischer value (97.5%-quantile) from the null distribution at the ANGENOMMENEN
#     Scenario (m_prior_init = 0).
#   - Empirical alpha error under alternative null scenarios (m_prior_init ± k·σ),
#     i.e., the proportion of test statistics that exceed crit_assumed.
# Only H0 distributions simulated (no HA).
################################################################################

function compute_alpha_curve(
    params;
    seed::Int = 1,
    validation_ks = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
    prior_ess_1::Int = 5,
    prior_ess_2::Int = 5,
    treatment_prior_shift::Real = -0.5,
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

    # Centers: index 1 is always the ASSUMED scenario (k=0), afterward the
    # alternative ±k·σ scenarios for each k > 0 in validation_ks.
    ks_local = Float64[Float64(k) for k in validation_ks]
    centers  = Float64[]
    # Ensure that k=0 occurs exactly once as the first center.
    push!(centers, m_prior_init)
    for k in ks_local
        if k > 0.0
            push!(centers, m_prior_init - k * sqrt(true_var))
            push!(centers, m_prior_init + k * sqrt(true_var))
        end
    end
    n_scen = length(centers)

    nw = max(1, nworkers())
    bs = clamp(ceil(Int, num_trials / (4 * nw)), 1, 2000)

    # Only H0-Tasks (mu1 = mu2 = c) — Power/HA is not measured.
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
