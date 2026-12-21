################################################################################
# explore_scenarios_backend.jl
#
# Thin wrappers that return the raw per-scenario samples of optimized designs,
# which the public functions of the Optimization backends (included below, not
# copied) discard. The Shiny app plots them:
#
#   AP:  get_null_distribution_ap(...) -> per-scenario values of the AP statistic
#        logit(pi^c_{T+1,1}) and the per-scenario and combined critical values
#   RT:  get_pvalue_distribution_randomization_test(...) -> per-scenario p-values
#        and observed t statistics of the randomization test. Its threshold is
#        alpha_level, applied within each trial.
#
# Worker setup and the heavy helpers (_simulate_max_crit_core, _ts_trial_unkv!,
# _split_by_a, _tstat_welch, _re_randomize!, nig_posterior_match, ...) come
# from the included backends. simulate_setup_ap_opt_robust.jl invokes addprocs
# (JULIA_NUM_WORKERS, default 25). The RT backend then sees nprocs()>1 and
# skips its own addprocs call.
################################################################################

# _ROOT points at the package root (2 levels up from this functions/ dir). The
# AP and RT backends live in the Optimization topic and are reused here.
const _ROOT = abspath(joinpath(@__DIR__, "..", ".."))

include(joinpath(_ROOT, "Optimization", "functions", "simulate_setup_ap_opt_robust.jl"))
include(joinpath(_ROOT, "Optimization", "functions", "simulate_setup_randomization_test_opt_robust.jl"))


################################################################################
# AP test: raw null distribution by scenario plus critical threshold.
#
# Calls the internal core and passes alloc_by_sid through. num_trials defaults
# to 50,000 as in the search, render_apstat.jl passes its own value.
#
# Return value (NamedTuple):
#   centers       :: Vector{Float64}          Scenario centers [0, -kσ, +kσ, ...]
#   h0_dists      :: Vector{Vector{Float64}}  H0 values of logit(pi^c_{T+1,1}) by scenario
#   ha_dists      :: Vector{Vector{Float64}}  HA values of logit(pi^c_{T+1,1}) by scenario
#   crits         :: Vector{Float64}          per-scenario H0 (1-alpha) quantile
#   crit_combined :: Float64                  combined threshold (crit_method)
#   alpha_level   :: Float64
#   powers        :: Vector{Float64}          power by scenario (against crit_combined)
#   num_trials    :: Int
################################################################################

function get_null_distribution_ap(
    params;
    seed::Int = 1,
    ks = [0.1],
    prior_ess_1::Int = 2,
    prior_ess_2::Int = 2,
    treatment_prior_shift::Real = 0.0,
    crit_method::String = "max",
    Tsize::Int = 140,
    run_in::Int = 140,
    num_trials::Int = 50000,
)
    avg_ens, min_power, alloc_by_sid, n_scen, alpha_level, num_trials,
        powers, centers, crit_combined, ens_vals, n1_by_sid =
        _simulate_max_crit_core(
            params; seed = seed, ks = ks,
            prior_ess_1 = prior_ess_1, prior_ess_2 = prior_ess_2,
            treatment_prior_shift = treatment_prior_shift,
            crit_method = crit_method, power_method = "min",
            Tsize = Tsize, run_in = run_in, num_trials = num_trials,
        )

    h0_dists = [alloc_by_sid[2i - 1] for i in 1:n_scen]
    ha_dists = [alloc_by_sid[2i]     for i in 1:n_scen]
    crits    = [quantile(h0_dists[i], 1 - alpha_level) for i in 1:n_scen]

    # Per-trial sample sizes by scenario (for the p* distribution):
    # h0_n1 under H0, ha_n1 under HA (avg_ens = mean(mean(ha_n1[i]))).
    h0_n1 = [n1_by_sid[2i - 1] for i in 1:n_scen]
    ha_n1 = [n1_by_sid[2i]     for i in 1:n_scen]

    return (; centers, h0_dists, ha_dists, crits, crit_combined,
              alpha_level, powers, avg_ens, num_trials, h0_n1, ha_n1)
end


################################################################################
# RT: copy of _randomization_test_one_arm (simulate_setup_randomization_test_opt_robust.jl)
# that returns the p-value and the observed t statistic instead of the rejection.
################################################################################

@everywhere function _randomization_test_one_arm_pval(;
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
    p_val  = (1 + C) / (n_randomizations + 1)
    reject = C <= _randomization_test_c_max(alpha_level, n_randomizations) ? 1 : 0
    return p_val, t_obs, N1, reject
end


@everywhere function single_trial_randomization_test_pval(
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    n_randomizations::Int, alpha_level::Float64,
    tpp::Int, decreasing::Bool,
    seed::Int,
)
    rng = StableRNG(seed)
    return _randomization_test_one_arm_pval(;
        Tsize=Tsize,
        true_mu_1=true_mu_1, true_mu_2=true_mu_2, true_sigma=true_sigma,
        par_1=par_1, par_2=par_2,
        tp=tp, N_init=N_init,
        n_randomizations=n_randomizations, alpha_level=alpha_level,
        tpp=tpp, decreasing=decreasing, rng=rng,
    )
end


@everywhere function _run_trial_batch_randomization_test_pval(
    seeds::AbstractVector{<:Integer},
    Tsize::Int,
    true_mu_1::Float64, true_mu_2::Float64, true_sigma::Float64,
    par_1::NamedTuple, par_2::NamedTuple,
    tp::Float64, N_init::Int,
    n_randomizations::Int, alpha_level::Float64,
    tpp::Int, decreasing::Bool,
)
    nb    = length(seeds)
    pvals = Vector{Float64}(undef, nb)
    tobs  = Vector{Float64}(undef, nb)
    n1s   = Vector{Int}(undef, nb)
    @inbounds for j in 1:nb
        p, t, n1, _ = single_trial_randomization_test_pval(
            Tsize, true_mu_1, true_mu_2, true_sigma,
            par_1, par_2, tp, N_init,
            n_randomizations, alpha_level,
            tpp, decreasing,
            seeds[j],
        )
        pvals[j] = p
        tobs[j]  = t
        n1s[j]   = n1
    end
    return pvals, tobs, n1s
end


################################################################################
# RT: single-trial view. Returns (t_obs, null_t) for one trial,
# so the within-trial rerandomization null distribution and the effective
# (alpha-quantile) threshold can be plotted directly.
################################################################################

function single_trial_randomization_test_nullt(
    params;
    seed::Int = 1,
    center::Float64 = 0.0,
    under_h0::Bool = true,
    prior_ess_1::Int = 2,
    prior_ess_2::Int = 2,
    treatment_prior_shift::Real = 0.0,
    Tsize::Int = 140,
    n_randomizations::Int = 1000,
)
    mu_prior_tuned        = Float64(params[1])
    N_init                = 2 * round(Int, Float64(params[2]) / 2)
    tp                    = Float64(params[3])
    treatment_prior_shift = Float64(treatment_prior_shift)

    true_gap   = 0.5
    true_sigma = 0.9
    tpp        = 0
    decreasing = true
    true_var   = true_sigma^2

    mu1 = under_h0 ? center : center - true_gap
    mu2 = center

    p_nig_1 = nig_posterior_match(prior_ess_1, 0.0, true_var)
    par_1 = (V = p_nig_1.V, a = p_nig_1.a,
             m = mu_prior_tuned + treatment_prior_shift, b = p_nig_1.b)
    p_nig_2 = nig_posterior_match(prior_ess_2, 0.0, true_var)
    par_2 = (V = p_nig_2.V, a = p_nig_2.a, m = mu_prior_tuned, b = p_nig_2.b)

    rng   = StableRNG(seed)
    Y_obs = Vector{Float64}(undef, Tsize)
    a_obs = Vector{Int}(undef, Tsize)
    _ts_trial_unkv!(
        Y_obs, a_obs;
        Tsize=Tsize, true_mu_1=mu1, true_mu_2=mu2, true_sigma=true_sigma,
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
    return (; t_obs, null_t, decreasing)
end


################################################################################
# RT: per-scenario p-values and observed t statistics under H0 and HA.
#
# Same scenarios, centres, seeds and priors as _simulate_robust_core
# (simulate_setup_randomization_test_opt_robust.jl), so the results match the
# optimization run. Each trial returns its p-value and t statistic instead of
# the rejection.
#
# Return value (NamedTuple):
#   centers   :: Vector{Float64}
#   h0_pvals  :: Vector{Vector{Float64}}   p-values by scenario under H0
#   ha_pvals  :: Vector{Vector{Float64}}   p-values by scenario under HA
#   h0_tobs   :: Vector{Vector{Float64}}   observed t by scenario under H0
#   ha_tobs   :: Vector{Vector{Float64}}
#   alphas    :: Vector{Float64}           empirical alpha = mean(p <= alpha_level)
#   powers    :: Vector{Float64}
#   alpha_level :: Float64
#   num_trials  :: Int
################################################################################

function get_pvalue_distribution_randomization_test(
    params;
    seed::Int = 1,
    ks = [0.1],
    prior_ess_1::Int = 2,
    prior_ess_2::Int = 2,
    treatment_prior_shift::Real = 0.0,
    Tsize::Int = 140,
    run_in::Int = 140,             # unused by the RT, kept for a uniform signature
    n_randomizations::Int = 1000,
    num_trials::Int = 2000,
)
    mu_prior_tuned        = Float64(params[1])
    N_init_raw            = Float64(params[2])
    tp                    = Float64(params[3])
    treatment_prior_shift = Float64(treatment_prior_shift)

    m_prior_init = 0.0
    true_gap     = 0.5
    true_sigma   = 0.9
    alpha_level  = 0.025
    tpp          = 0
    decreasing   = true

    N_init = 2 * round(Int, N_init_raw / 2)

    true_mu  = 0.0
    true_var = true_sigma^2

    p_nig_1       = nig_posterior_match(prior_ess_1, true_mu, true_var)
    par_1 = (V = p_nig_1.V, a = p_nig_1.a,
             m = mu_prior_tuned + treatment_prior_shift, b = p_nig_1.b)

    p_nig_2       = nig_posterior_match(prior_ess_2, true_mu, true_var)
    par_2 = (V = p_nig_2.V, a = p_nig_2.a, m = mu_prior_tuned, b = p_nig_2.b)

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
            push!(tasks, (2i - 1, batch, c,           c))
        end
        for batch in _make_batches(ha_seeds, bs)
            push!(tasks, (2i,     batch, c - true_gap, c))
        end
    end

    all_results = pmap(tasks) do (sid, batch_seeds, mu1, mu2)
        p, t, n1 = _run_trial_batch_randomization_test_pval(
            batch_seeds, Tsize, mu1, mu2, true_sigma,
            par_1, par_2, tp, N_init,
            n_randomizations, alpha_level,
            tpp, decreasing,
        )
        (sid, p, t, n1)
    end

    n_sids   = 2 * n_scen
    pval_sid = Dict(i => Float64[] for i in 1:n_sids)
    tobs_sid = Dict(i => Float64[] for i in 1:n_sids)
    n1_sid   = Dict(i => Int[]     for i in 1:n_sids)
    for (sid, p, t, n1) in all_results
        append!(pval_sid[sid], p)
        append!(tobs_sid[sid], t)
        append!(n1_sid[sid],   n1)
    end

    h0_pvals = [pval_sid[2i - 1] for i in 1:n_scen]
    ha_pvals = [pval_sid[2i]     for i in 1:n_scen]
    h0_tobs  = [tobs_sid[2i - 1] for i in 1:n_scen]
    ha_tobs  = [tobs_sid[2i]     for i in 1:n_scen]
    # Per-trial sample sizes by scenario (for the p* distribution).
    h0_n1    = [n1_sid[2i - 1]   for i in 1:n_scen]
    ha_n1    = [n1_sid[2i]       for i in 1:n_scen]

    alphas = [mean(h0_pvals[i] .<= alpha_level) for i in 1:n_scen]
    powers = [mean(ha_pvals[i] .<= alpha_level) for i in 1:n_scen]

    return (; centers, h0_pvals, ha_pvals, h0_tobs, ha_tobs,
              alphas, powers, alpha_level, num_trials, h0_n1, ha_n1)
end
