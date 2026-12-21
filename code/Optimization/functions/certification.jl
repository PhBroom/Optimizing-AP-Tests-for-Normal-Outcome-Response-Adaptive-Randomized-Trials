################################################################################
# certification.jl
#
# Lipschitz certificate of the worst-case type I error of an AP design over the
# standardized null shifts u in [-k, k] (supplement, sec:lipschitz_certificate).
# In this file c is the null shift on the outcome scale, c = u*sigma, not the
# tuning parameter.
#
# Supplement references: the probit alpha curve is sqrt(M)-Lipschitz with
# M = Tsize (thm:probit_lipschitz). Clopper-Pearson (CP) bounds at fixed
# locations and the sawtooth envelope give a (1 - delta) upper bound CERT at a
# fixed threshold (sec:cert_fixed_crit). The staged bisection keeps it
# (prop:staged). Conditions cited below:
#   (V1) crit is fixed before its certification sample is drawn
#   (V2) locations and budgets are fixed in advance
#   (V3) fresh, disjoint seeds
#   (V4) delta is spent once
#   (V5) no degeneracy (CP upper bound 1 -> fail)
#
# Production: certify_min_crit_staged (experiments/hyperopt_grid_ap.py,
# ess_variability_ap.py). certify_alpha also serves the fixed-q stress test
# (supplementary/fixed_q_certificate_validation). The other public functions
# are research variants that no delivered result uses.
#
# Includes worst_case_backend.jl, so the AP statistic is that of the search
# backend and Config, collect_T, q_of_c, power_benefit, interval and
# SEED_SPACING are available. No second AP backend is loaded (no @everywhere
# redefinitions). Functions called from Python (juliacall) return plain tuples.
################################################################################

include(joinpath(@__DIR__, "worst_case_backend.jl"))

using Distributions, Statistics

# ── Seed discipline (V3) ──────────────────────────────────────────────────────
# Each evaluation gets its own seed_base = seed * CERT_SEED_STRIDE. All
# seed_offsets within an evaluation (bands 5000 to 39000 times SEED_SPACING,
# below) lie strictly below CERT_SEED_STRIDE, so seeds never overlap. Bands
# used in worst_case_backend: 0, 1..n_grid, 2000+i, 3000+i, 990/992/993/994,
# all below 5000 and so disjoint from the bands here.
const CERT_SEED_STRIDE = 40_000 * SEED_SPACING   # = 2.0e10 > max seed_offset (~1.6e10)

# Int arithmetic wraps silently on overflow, so the block base is checked.
function _cert_seed_base(seed)
    @assert 0 < seed < typemax(Int) ÷ CERT_SEED_STRIDE - 1 "certificate seed outside the Int64 block range"
    return Int(seed) * CERT_SEED_STRIDE
end

# Seed bands (multiples of SEED_SPACING), pairwise disjoint:
const SB_CERT   = 5000    # certify_alpha / certification sample per point
const SB_SEL    = 5500    # split sample: independent selection sample per point
const SB_EXPL_Q = 6000    # exploration: q(c) on the exploration grid
const SB_EXPL_P = 6500    # exploration: power/ENS under HA
const SB_DISC_H = 7000    # discrete_maxcrit: H0 quantile per centre
const SB_DISC_P = 7100    # discrete_maxcrit: power/ENS per centre
const SB_STAGE  = 10_000  # staged bisection: stage s occupies (SB_STAGE + s*1500 + i),
                          # s <= 16, i <= n_points <= 1400 -> max ~ 35_400 < 40_000
const SB_DIAG   = 38_000  # diagnostic: independent alpha re-estimate at the end
const SB_SCAN   = 39_000  # cheap alpha-curve scan (location of the worst case)
const SB_BND_H  = 37_000  # boundary_maxcrit: H0 quantiles at both boundary points
const SB_BND_P  = 37_100  # boundary_maxcrit: power/ENS per HA centre

# ── M and the Lipschitz constant ──────────────────────────────────────────────
# The AP statistic is the log-odds of the allocation probability of patient
# Tsize+1 after all Tsize outcomes, so M = Tsize.
M_ap(cfg::Config) = cfg.Tsize
lipschitz_c(cfg::Config) = sqrt(M_ap(cfg)) / cfg.true_sigma   # constant in c = u*sigma: sqrt(M)/sigma

# ── Clopper-Pearson upper bound ───────────────────────────────────────────────
# Exact one-sided upper confidence bound for alpha from x of n. x == n gives
# 1.0 (Beta(n+1, 0) is undefined, degeneracy V5).
function cp_upper(x::Int, n::Int, tail::Float64)
    x >= n && return 1.0
    return quantile(Beta(x + 1, n - x), 1 - tail)
end

# Exact two-sided Clopper-Pearson confidence interval, level `conf`
# (default 0.95, (1-conf)/2 per tail). For pointwise significance tests along
# a scanned alpha curve (scan_alpha_curve_ci below).
function cp_interval(x::Int, n::Int, conf::Float64 = 0.95)
    a  = (1 - conf) / 2
    lo = x == 0 ? 0.0 : quantile(Beta(x, n - x + 1), a)
    hi = x == n ? 1.0 : quantile(Beta(x + 1, n - x), 1 - a)
    return lo, hi
end

# ── Probit sawtooth envelope (supplement, eq:sawtooth) ─────────────────────────
# Conservative maximum of U(c) = min_i (gbars_i + L*|c - c_i|) over [a, b]: the
# boundary segments and the vertices of neighbouring pairs. An infinite
# coefficient (CP upper bound 1) gives Inf, so the certificate fails.
function probit_sawtooth_max(cs::Vector{Float64}, gbars::Vector{Float64},
                             L::Float64, a::Float64, b::Float64)
    p     = sortperm(cs)
    cs_s  = cs[p]
    gb_s  = gbars[p]
    any(isinf, gb_s) && return Inf
    hull = max(gb_s[1] + L * (cs_s[1] - a), gb_s[end] + L * (b - cs_s[end]))
    @inbounds for i in 1:length(cs_s)-1
        hull = max(hull, 0.5 * (gb_s[i] + gb_s[i+1]) + 0.5 * L * (cs_s[i+1] - cs_s[i]))
    end
    return hull
end

# ── Config construction from Hyperopt parameters ────────────────────────────────────────
# N_init is rounded to an even value (>= 2), as in the search backend.
function _build_cfg(mu, N, tp, k, ess_2; ess_1, Tsize, run_in, true_sigma,
                    alpha_target, true_gap, lipschitz_delta, seed)
    N_even = max(2, 2 * round(Int, Float64(N) / 2))
    return Config(
        mu_prior   = Float64(mu),
        N_init     = N_even,
        tp         = Float64(tp),
        k          = Float64(k),
        ess_1      = Int(ess_1),
        ess_2      = Int(ess_2),
        Tsize      = Int(Tsize),
        run_in     = Int(run_in),
        true_sigma = Float64(true_sigma),
        alpha_level = Float64(alpha_target),
        true_gap   = Float64(true_gap),
        delta      = Float64(lipschitz_delta),   # one-sided confidence, also for the q exploration buffer
        seed_base  = _cert_seed_base(seed),
    )
end

################################################################################
# Core: one-shot certificate at a fixed crit
################################################################################

# Returns a NamedTuple (used only internally in Julia).
function certify_alpha(cfg::Config, crit::Float64, cs::Vector{Float64};
                       n_i::Int, lipschitz_delta::Float64,
                       seed_block::Int = SB_CERT, alpha_target::Float64 = cfg.alpha_level)
    lo, hi = interval(cfg)
    n      = length(cs)
    L      = lipschitz_c(cfg)
    isfinite(crit) || throw(ArgumentError("crit must be finite"))
    0 < n_i <= SEED_SPACING || throw(ArgumentError("n_i must be in 1:SEED_SPACING"))
    0 < lipschitz_delta < 1 || throw(ArgumentError("lipschitz_delta must lie in (0, 1)"))
    0 < alpha_target < 1 || throw(ArgumentError("alpha_target must lie in (0, 1)"))
    n >= 2 || throw(ArgumentError("at least two validation locations are required"))
    all(isfinite, cs) || throw(ArgumentError("validation locations must be finite"))
    length(unique(cs)) == n || throw(ArgumentError("validation locations must be distinct"))
    all(c -> lo <= c <= hi, cs) || throw(ArgumentError("validation locations must lie in [lo, hi]"))
    isfinite(L) && L > 0 || throw(ArgumentError("the Lipschitz constant must be finite and positive"))
    tail   = lipschitz_delta / n                 # union bound over the n points
    xs     = Vector{Int}(undef, n)
    abars  = Vector{Float64}(undef, n)
    for i in 1:n
        # fresh, disjoint seeds per point (V3)
        T        = collect_T(cfg, cs[i]; n_trials = n_i,
                             seed_offset = (seed_block + i) * SEED_SPACING)
        xs[i]    = count(>(crit), T)
        abars[i] = cp_upper(xs[i], n_i, tail)
    end
    gbars = [ab >= 1.0 ? Inf : quantile(Normal(), ab) for ab in abars]
    hull  = probit_sawtooth_max(cs, gbars, L, lo, hi)
    cert  = isinf(hull) ? 1.0 : cdf(Normal(), hull)
    return (CERT = cert, pass = cert <= alpha_target, xs = xs, abars = abars,
            cs = cs, n_i = n_i, n_points = n, lipschitz_delta = lipschitz_delta,
            L = L, crit = crit, alpha_target = alpha_target)
end

################################################################################
# Research variant: certificate per search evaluation (Python interface)
################################################################################

# Return value (Tuple): (avg_ens, min_power, CERT, cert_pass, crit_final, c_star)
#
# Choice of crit (step 2): between the cert_n_points the constant sqrt(M) leaves
# a probit coverage gap gap = L*Delta/2. For the envelope to stay below
# alpha_target, alpha at the points must lie below
# alpha_eff = Phi(Phi^{-1}(alpha_target) - gap - cert_margin), cert_margin being
# an extra probit buffer for CP and MC noise. crit_final is the largest
# (1 - alpha_eff) quantile over the exploration grid (independent exploration
# seeds, so V1 and V3 hold).
function certified_objective(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9,
        alpha_target = 0.025, true_gap = 0.5, lipschitz_delta = 0.025,
        explore_pts = 13, explore_trials = 20_000,
        cert_n_points = 41, cert_trials = 30_000, cert_margin = 0.2, seed = 1)

    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)

    # Probit coverage gap of the certification grid and target level at the points.
    gap       = lipschitz_c(cfg) * ((hi - lo) / (cert_n_points - 1)) / 2
    z_t       = quantile(Normal(), alpha_target)
    alpha_eff = cdf(Normal(), z_t - gap - cert_margin)
    lev       = 1 - alpha_eff

    # Step 1 (exploration, q scale): per centre the (1 - alpha_eff) quantile (for
    # crit) and the (1 - alpha_target) quantile (to locate the worst case c*).
    ecs   = collect(range(lo, hi; length = explore_pts))
    cands = similar(ecs); locs = similar(ecs)
    for (j, c) in enumerate(ecs)
        T        = collect_T(cfg, c; n_trials = explore_trials,
                             seed_offset = (SB_EXPL_Q + j) * SEED_SPACING)
        cands[j] = quantile(T, lev)
        locs[j]  = quantile(T, 1 - alpha_target)
    end
    c_star = ecs[argmax(locs)]

    # Step 2 (crit fixed, V1): covers the gap at all exploration centres.
    crit_final = maximum(cands)

    # Step 3: one certificate with fresh seeds.
    ccs  = collect(range(lo, hi; length = cert_n_points))
    cert = certify_alpha(cfg, crit_final, ccs; n_i = cert_trials,
                         lipschitz_delta = lipschitz_delta, seed_block = SB_CERT,
                         alpha_target = alpha_target)

    # Step 4: power/ENS at crit_final under HA (minimum power over the centres).
    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(ecs)
        pw, en, _ = power_benefit(cfg, c, crit_final; n_trials = explore_trials,
                                  seed_offset = (SB_EXPL_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end

    return (mean(enss), minimum(powers), cert.CERT, cert.pass, crit_final, c_star)
end

################################################################################
# Discrete max-crit over {0, ±k*sigma} and the final check of a fixed design
################################################################################

# Internal core: discrete max-crit over {0, ±k*sigma} and power/ENS per centre.
function _discrete_maxcrit(cfg::Config; num_trials::Int)
    sig     = cfg.true_sigma
    k       = cfg.k
    centers = [0.0, -k * sig, k * sig]
    crits   = Float64[]
    for (j, c) in enumerate(centers)
        q, _ = q_of_c(cfg, c; n_trials = num_trials,
                      seed_offset = (SB_DISC_H + j) * SEED_SPACING, n_boot = 0)
        push!(crits, q)
    end
    crit_combined = maximum(crits)
    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(centers)
        pw, en, _ = power_benefit(cfg, c, crit_combined; n_trials = num_trials,
                                  seed_offset = (SB_DISC_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end
    return centers, crit_combined, powers, enss
end

# Hot loop (Python): (avg_ens, min_power, crit_combined).
function discrete_maxcrit_objective(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9,
        alpha_target = 0.025, true_gap = 0.5, num_trials = 20_000, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = 0.025, seed = seed)
    _, crit_combined, powers, enss = _discrete_maxcrit(cfg; num_trials = num_trials)
    return (mean(enss), minimum(powers), crit_combined)
end

# Breakdown of a selected design (Python): (avg_ens, min_power, crit_combined, centers, powers).
function discrete_maxcrit_full(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9,
        alpha_target = 0.025, true_gap = 0.5, num_trials = 20_000, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = 0.025, seed = seed)
    centers, crit_combined, powers, enss = _discrete_maxcrit(cfg; num_trials = num_trials)
    return (mean(enss), minimum(powers), crit_combined, centers, powers)
end

# Final check (Python): certify a fixed design and crit over the interval.
# Return value (Tuple): (CERT, cert_pass, crit, cert_n_points, cert_trials, lipschitz_delta)
function certify_design(mu, N, tp, k, ess_2, crit;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9,
        alpha_target = 0.025, true_gap = 0.5, lipschitz_delta = 0.025,
        cert_n_points = 41, cert_trials = 30_000, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    ccs    = collect(range(lo, hi; length = cert_n_points))
    cert   = certify_alpha(cfg, Float64(crit), ccs; n_i = cert_trials,
                           lipschitz_delta = lipschitz_delta, seed_block = SB_CERT,
                           alpha_target = alpha_target)
    return (cert.CERT, cert.pass, Float64(crit), cert_n_points, cert_trials, lipschitz_delta)
end

################################################################################
# Research variant: smallest certified crit for fixed designs
#
# Finds the smallest crit per design that passes the certificate (highest
# power) for two point placements, a dense uniform grid and adaptive
# Piyavskii-Shubert placement, and compares their cost.
#
# The crit search keeps V1 by a split sample (Clopper-Pearson, not DKW, whose
# uniform band is far too wide in the small-alpha tail). Two independent H0
# samples per centre:
#   - selection sample: searches the smallest crit whose CP envelope stays below
#     a slightly conservative target (exploration, no guarantee)
#   - certification sample: certifies this fixed crit by CP (V1 holds because
#     crit does not depend on it). CERT = Phi(envelope), pass = CERT <= target.
# Both use the Lipschitz envelope and a union over the n centres (delta/n).
################################################################################

# CP probit envelope at a FIXED crit from counts (counts_i = #{T_i > crit}).
function _cp_hull(centers::Vector{Float64}, counts::Vector{Int}, n_i::Int,
                  tail::Float64, L::Float64, lo::Float64, hi::Float64)
    n = length(centers)
    gbars = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        aup = cp_upper(counts[i], n_i, tail)
        gbars[i] = aup >= 1.0 ? Inf : quantile(Normal(), aup)
    end
    hull = probit_sawtooth_max(centers, gbars, L, lo, hi)
    return isinf(hull) ? 1.0 : cdf(Normal(), hull)
end

_counts_gt(Ts::Vector{Vector{Float64}}, crit::Float64) =
    [length(T) - searchsortedlast(T, crit) for T in Ts]

# Smallest crit with CP envelope <= target on the selection sample (free search).
function _select_min_crit(centers::Vector{Float64}, Ts_sel::Vector{Vector{Float64}},
                          n_i::Int, L::Float64, lo::Float64, hi::Float64,
                          tail::Float64, target::Float64; n_crit_grid::Int = 600)
    hi_c = maximum(maximum(T) for T in Ts_sel)
    lo_c = minimum(quantile(T, 1 - min(0.5, 4 * target)) for T in Ts_sel)
    grid = range(lo_c, hi_c; length = n_crit_grid)
    crit_sel = hi_c
    for crit in grid
        crit_sel = crit
        if _cp_hull(centers, _counts_gt(Ts_sel, crit), n_i, tail, L, lo, hi) <= target
            break
        end
    end
    return crit_sel
end

# Core: split-sample certificate at `centers`. Return value (tuple, 8):
# (crit_cert, CERT, certified, min_power, mean_ens, c_star, n_points, total_trials)
# total_trials = H0-Trials (Selektion + certification) = 2*n*cert_trials.
function _certify_eval_core(cfg::Config, centers::Vector{Float64};
        cert_trials::Int, lipschitz_delta::Float64, alpha_target::Float64,
        ha_centers::Vector{Float64}, sel_target_factor::Float64 = 0.85)
    lo, hi = interval(cfg)
    L = lipschitz_c(cfg)
    n = length(centers)
    tail = lipschitz_delta / n
    Ts_sel  = [sort!(collect_T(cfg, centers[i]; n_trials = cert_trials,
                     seed_offset = (SB_SEL  + i) * SEED_SPACING)) for i in 1:n]
    Ts_cert = [sort!(collect_T(cfg, centers[i]; n_trials = cert_trials,
                     seed_offset = (SB_CERT + i) * SEED_SPACING)) for i in 1:n]

    # Selection (independent sample): smallest crit for a slightly conservative
    # target, so the one-shot certificate passes reliably on a fresh sample.
    crit_sel = _select_min_crit(centers, Ts_sel, cert_trials, L, lo, hi, tail,
                                alpha_target * sel_target_factor)

    # Certificate at the fixed crit (fresh sample, V1).
    counts_c  = _counts_gt(Ts_cert, crit_sel)
    CERT      = _cp_hull(centers, counts_c, cert_trials, tail, L, lo, hi)
    certified = CERT <= alpha_target

    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(ha_centers)
        pw, en, _ = power_benefit(cfg, c, crit_sel; n_trials = cert_trials,
                                  seed_offset = (SB_EXPL_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end
    js = argmax(counts_c)
    return (crit_sel, CERT, certified, minimum(powers), mean(enss),
            centers[js], n, 2 * n * cert_trials)
end

# Method A: dense uniform grid (n_points, default 240).
# Return value (Tuple, 11):
# (crit_disc, power_disc, ens_disc, crit_cert, CERT, certified, power_cert, ens_cert,
#  c_star, n_points, total_trials)
function certify_eval_uniform(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_points = 240, cert_trials = 20_000,
        ha_pts = 3, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    centers = collect(range(lo, hi; length = n_points))
    ha      = collect(range(lo, hi; length = ha_pts))
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = cert_trials)
    r = _certify_eval_core(cfg, centers; cert_trials = cert_trials,
            lipschitz_delta = lipschitz_delta, alpha_target = alpha_target, ha_centers = ha)
    return (crit_disc, minimum(pdisc), mean(edisc),
            r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])
end

# Method B: adaptive placement (Piyavskii-Shubert on the q scale, exploration
# seeds), then the CP certificate at the placed centres (fresh seeds). n_points
# sets the budget (anchors and iterations). Returns as certify_eval_uniform.
function certify_eval_adaptivee(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_points = 60, cert_trials = 20_000,
        explore_trials = 15_000, ha_pts = 3, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    ha = collect(range(lo, hi; length = ha_pts))
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = cert_trials)

    # Placement: opt_lipschitz on an exploration config (only the centres count).
    cfg_expl = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                          true_sigma = true_sigma, alpha_target = alpha_target,
                          true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    cfg_expl.n_trials = explore_trials
    cfg_expl.n_trials_anchor = explore_trials
    cfg_expl.n_boot = 0
    tr = opt_lipschitz(cfg_expl; n_iter = max(1, n_points - 3))
    centers = sort(unique(round.(tr.cs; digits = 6)))

    r = _certify_eval_core(cfg, centers; cert_trials = cert_trials,
            lipschitz_delta = lipschitz_delta, alpha_target = alpha_target, ha_centers = ha)
    return (crit_disc, minimum(pdisc), mean(edisc),
            r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8])
end

################################################################################
# Scaling study: dense uniform grid, several confidence levels in one pass.
# The H0/HA samples do not depend on lipschitz_delta, so collect them once,
# evaluate all deltas cheaply (only crit-selection + CP-envelope + power counting).
# ENS is independent of crit (allocation), so compute it once. Return value: vector of
# Float64 11-tuples (one entry per delta):
#   (delta, crit_disc, pow_disc, ens_disc, crit_cert, CERT, certified01,
#    pow_cert, ens, c_star, total_trials)
################################################################################
function certify_eval_uniform_multi(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_deltas = [0.025], n_points = 500, cert_trials = 20_000,
        ha_pts = 3, sel_target_factor = 0.85, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = first(lipschitz_deltas), seed = seed)
    lo, hi = interval(cfg)
    L = lipschitz_c(cfg)
    n = n_points
    centers = collect(range(lo, hi; length = n))
    ha      = collect(range(lo, hi; length = ha_pts))

    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = cert_trials)
    pow_disc = minimum(pdisc); ens_disc = mean(edisc)

    # H0 split samples (once).
    Ts_sel  = [sort!(collect_T(cfg, centers[i]; n_trials = cert_trials,
                     seed_offset = (SB_SEL  + i) * SEED_SPACING)) for i in 1:n]
    Ts_cert = [sort!(collect_T(cfg, centers[i]; n_trials = cert_trials,
                     seed_offset = (SB_CERT + i) * SEED_SPACING)) for i in 1:n]

    # HA samples (once): sorted T under HA per center + ENS (independent of crit).
    Ths   = Vector{Vector{Float64}}(undef, ha_pts)
    ens_h = Vector{Float64}(undef, ha_pts)
    for (j, c) in enumerate(ha)
        Th, N1  = _run_ap(cfg, c - cfg.true_gap, c; n_trials = cert_trials,
                          seed_offset = (SB_EXPL_P + j) * SEED_SPACING)
        Ths[j]  = sort!(Th)
        ens_h[j] = mean(N1)
    end
    ens = mean(ens_h)

    out = Vector{NTuple{11,Float64}}()
    for delta in lipschitz_deltas
        tail     = delta / n
        crit_sel = _select_min_crit(centers, Ts_sel, cert_trials, L, lo, hi, tail,
                                    alpha_target * sel_target_factor)
        counts_c = _counts_gt(Ts_cert, crit_sel)
        CERT     = _cp_hull(centers, counts_c, cert_trials, tail, L, lo, hi)
        cert01   = CERT <= alpha_target ? 1.0 : 0.0
        pmin     = minimum((length(Ths[j]) - searchsortedlast(Ths[j], crit_sel)) / cert_trials
                           for j in 1:ha_pts)
        c_star   = centers[argmax(counts_c)]
        push!(out, (Float64(delta), crit_disc, pow_disc, ens_disc, crit_sel, CERT,
                    cert01, pmin, ens, c_star, Float64(2 * n * cert_trials)))
    end
    return out
end

################################################################################
# Production certificate: K-stage bisection towards the smallest certified
# threshold, delta split over the stages (supplement, sec:staged_bisection).
#
# Guarantee:
#   - K, n_points, cert_trials, and delta allocation (delta/K per stage) are fixed
#     in advance (V2, V4). Each stage tests one candidate crit_s that depends only
#     on earlier stages and the pilot (V1 per stage), using a fresh sample from a
#     separate seed band (V3).
#   - Neighbour argument (supplement, sec:cert_fixed_crit): given
#     crit_s, fix a maximiser u* of alpha(., crit_s) and its two neighbouring
#     locations. If their two CP bounds cover, the sawtooth term of that pair
#     (probit_sawtooth_max takes the maximum over neighbouring pairs and the two
#     edges) is >= Phi^{-1}(sup alpha), whatever happens at the other locations.
#     So the pointwise tail is (delta/K)/2, and a union over the K stages gives a
#     false-certification probability of at most delta.
#   - Hence, with probability at least 1-delta, CERT_s <= alpha_target for the
#     reported stage implies sup_c alpha(c, crit_s) <= alpha_target. The
#     returned value is the smallest crit_s certified in this way.
#   - The pilot has no proof obligation. It only affects convergence speed.
#
# Residual slack equals the coverage gap, CP uncertainty, and bisection resolution.
# All three approach zero with more computation. The limit is the true minimum crit
# satisfying sup_c alpha(c) = alpha_target.
#
# Return value (Tuple, 12):
#   (crit_disc, pow_disc, ens, crit_cert, CERT, certified, pow_cert,
#    c_star, alpha_at_cstar_diag, n_stages_used, bracket_width, total_trials)
# With return_details = true, 7 more: (powers, enss, ha_centers, tested_crits,
#    stage_certs, stage_counts, locations).
################################################################################
# Exceedance counts of one stage in a single pmap: all (location, trial range)
# tasks go to the workers at once and each returns only its count of T > crit.
# Seeds and trials are those of collect_T(cfg, centers[i]; seed_offset =
# seed_offsets[i]) and integer counts add exactly, so counts[i] equals
# count(>(crit), collect_T(...)) for every location (all counts are kept).
function _stage_counts(cfg::Config, centers::Vector{Float64}, crit::Float64;
                       n_trials::Int, seed_offsets::Vector{Int})
    par_1, par_2 = make_priors(cfg)
    _ts, _sig = cfg.Tsize, cfg.true_sigma
    _tp, _ni, _ri, _tpp, _dec = cfg.tp, cfg.N_init, cfg.run_in, cfg.tpp, cfg.decreasing
    n = length(centers)
    per_location = max(1, cld(16 * max(1, nworkers()), n))   # about 16 tasks per worker
    bs = cld(n_trials, per_location)
    tasks = Tuple{Int, Float64, Vector{Int}}[]
    for i in 1:n
        first_seed = cfg.seed_base + seed_offsets[i]
        for batch in _make_batches(collect((first_seed + 1):(first_seed + n_trials)), bs)
            push!(tasks, (i, centers[i], batch))
        end
    end
    results = pmap(tasks) do (i, c, batch)
        T, _ = _run_trial_batch_ap(batch, _ts, c, c, _sig, par_1, par_2,
                                   _tp, _ni, _ri, _tpp, _dec)
        (i, count(>(crit), T))
    end
    counts = zeros(Int, n)
    for (i, cnt) in results
        counts[i] += cnt
    end
    return counts
end

function certify_min_crit_staged(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_points = 360, cert_trials = 100_000,
        K = 8, pilot_trials = 20_000, ha_pts = 3, diag_trials = 200_000,
        initial_crit = nothing, return_details = false, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    L    = lipschitz_c(cfg)
    n    = n_points
    tail = (lipschitz_delta / K) / 2          # Two neighbours of the maximiser, union over stages
    centers = collect(range(lo, hi; length = n))
    ha      = collect(range(lo, hi; length = ha_pts))

    # Seed-band discipline: SB_SEL+i must end before SB_EXPL_P+j, staged
    # blocks are 1500 offsets apart, and no per-point trial range may spill
    # into the next SEED_SPACING block.
    @assert n_points <= 1000 "n_points > 1000 overlaps selection/final-power seed bands"
    @assert K <= 16 "K > 16 exceeds the staged certificate seed band"
    @assert ha_pts <= 500 "ha_pts > 500 overlaps final-power/discrete seed bands"
    @assert max(cert_trials, pilot_trials, diag_trials) < SEED_SPACING

    # Reference: discrete maximum crit + power there.
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = pilot_trials)

    # Pilot (no proof obligation): candidate + initial bracket from a small sample.
    Ts_pilot = [sort!(collect_T(cfg, centers[i]; n_trials = pilot_trials,
                      seed_offset = (SB_SEL + i) * SEED_SPACING)) for i in 1:n]
    cand = _select_min_crit(centers, Ts_pilot, pilot_trials, L, lo, hi, tail,
                            alpha_target)      # factor 1.0: targets the threshold exactly
    initial = initial_crit === nothing ? nothing : Float64(initial_crit)
    initial === nothing || isfinite(initial) ||
        throw(ArgumentError("initial_crit must be finite or nothing"))
    # The bracket must contain the stage-1 threshold (the pilot candidate can lie
    # below crit_disc).
    first = initial === nothing ? cand : initial
    lo_c = min(crit_disc, first)
    hi_pilot = maximum(maximum(T) for T in Ts_pilot)
    hi_c = max(hi_pilot, first)

    # K stages: stage 1 tests the fixed screening threshold if provided, else the
    # pilot candidate, then bisection.
    best_crit = NaN; best_CERT = NaN; certified = false; used = 0
    tested_crits = Float64[]
    stage_certs = Float64[]                     # CERT of every stage
    stage_counts = Vector{Int}[]                # exceedance counts per stage and location
    # If supplied, the screening threshold is fixed before certificate data
    # are generated and is tested exactly at the first prespecified look.
    crit_s = first
    for s in 1:K
        used = s
        push!(tested_crits, crit_s)
        counts = _stage_counts(cfg, centers, crit_s; n_trials = cert_trials,
                               seed_offsets = [(SB_STAGE + s * 1500 + i) * SEED_SPACING for i in 1:n])
        CERT_s = _cp_hull(centers, counts, cert_trials, tail, L, lo, hi)
        push!(stage_certs, CERT_s); push!(stage_counts, counts)
        if CERT_s <= alpha_target
            certified = true
            if isnan(best_crit) || crit_s < best_crit
                best_crit = crit_s; best_CERT = CERT_s
            end
            hi_c = crit_s                       # certified -> try lower
        else
            lo_c = crit_s                       # not certified -> higher
        end
        crit_s = (lo_c + hi_c) / 2
    end
    if !certified                               # no stage certified
        best_crit = hi_c; best_CERT = 1.0       # honest failure (no certificate)
    end

    # Power/ENS at the certified crit (HA).
    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(ha)
        pw, en, _ = power_benefit(cfg, c, best_crit; n_trials = cert_trials,
                                  seed_offset = (SB_EXPL_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end

    # Diagnostic (no proof obligation): independent alpha re-estimate at the
    # pilot argmax, to show how close the realized sup alpha is to alpha_target.
    counts_p = _counts_gt(Ts_pilot, best_crit)
    c_star   = centers[argmax(counts_p)]
    a_diag   = alpha_of_c(cfg, c_star, best_crit; n_trials = diag_trials,
                          seed_offset = SB_DIAG * SEED_SPACING)

    # Trial accounting includes the separate three-point discrete diagnostic:
    # three H0 plus three HA samples, each of size pilot_trials.
    total = 6 * pilot_trials + n * pilot_trials + used * n * cert_trials +
            ha_pts * cert_trials + diag_trials
    base = (crit_disc, minimum(pdisc), mean(enss), best_crit, best_CERT,
            certified, minimum(powers), c_star, a_diag, Float64(used),
            hi_c - lo_c, Float64(total))
    # Details: per-alternative power/ENS, alternatives, then per stage the tested
    # threshold, its CERT and its exceedance counts at the certificate locations.
    return return_details ?
        (base..., powers, enss, ha, tested_crits, stage_certs, stage_counts, centers) : base
end

################################################################################
# Research variant (zoom): staged bisection with adaptive point placement and
# trial budgets concentrated where alpha(c) is near its maximum.
#
# Motivation: most of the residual gap of the uniform staged bisection is CP
# noise and grid-coverage gap, and both matter mainly near the maximum of
# alpha(c). Uniform points and budgets spend most of the compute on points whose
# sawtooth vertices lie far below the target.
#
# Proof compliance (the same components as certify_min_crit_staged):
#   - Point locations and budgets n_i may be derived from a pilot (V2). They are
#     fixed before certification samples are drawn. The pilot uses a separate
#     seed band (V3).
#   - The union bound only requires sum_i tail_i <= delta/K per stage. Here
#     tail_i is proportional to budget n_i, so binding points receive more delta.
#     Every fixed weighting is valid (V4).
#   - K stages use fresh samples at each stage, as before.
#
# Fail-safe: if the pilot misidentifies the hot region, coarse backbone points
# cover the full interval. CERT then remains high and bisection converges to a
# more conservative crit. The 1-delta guarantee does not depend on pilot quality,
# pilot quality affects sharpness, not validity.
#
# Return value (tuple, 15), fields 1 to 12 as in certify_min_crit_staged:
#   (crit_disc, pow_disc, ens, crit_cert, CERT, certified, pow_cert,
#    c_star, alpha_at_cstar_diag, n_stages_used, bracket_width, total_trials,
#    hot_lo, hot_hi, n_points_total)
################################################################################

# CP probit envelope with per-point budgets n_i and per-point tails tail_i.
function _cp_hull_weighted(centers::Vector{Float64}, counts::Vector{Int},
                           n_is::Vector{Int}, tails::Vector{Float64},
                           L::Float64, lo::Float64, hi::Float64)
    n = length(centers)
    gbars = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        aup = cp_upper(counts[i], n_is[i], tails[i])
        gbars[i] = aup >= 1.0 ? Inf : quantile(Normal(), aup)
    end
    hull = probit_sawtooth_max(centers, gbars, L, lo, hi)
    return isinf(hull) ? 1.0 : cdf(Normal(), hull)
end

function certify_min_crit_staged_zoom(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025,
        # Point sets/budgets: coarse backbone (cold) + dense hot region (hot)
        n_cold = 60, n_hot = 240, trials_cold = 20_000, trials_hot = 120_000,
        # hot region from the pilot: points with probit alpha >= max - hot_margin,
        # expanded by hot_pad_cells pilot cells on each side
        hot_margin_probit = 0.6, hot_pad_cells = 1.0,
        K = 8, pilot_points = 120, pilot_trials = 20_000,
        ha_pts = 3, diag_trials = 200_000, seed = 1)

    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    L = lipschitz_c(cfg)
    ha = collect(range(lo, hi; length = ha_pts))

    # Seed-band discipline (V3): Pilot < 500 points (band SB_SEL..SB_EXPL_Q),
    # stage band supports s <= 16, i <= 1400, trials < SEED_SPACING per point.
    @assert pilot_points <= 450 "pilot_points > 450 exceeds the SB_SEL-Seed-Band"
    @assert K <= 16 "K > 16 exceeds the SB_STAGE-Seed-Band"
    @assert n_cold + n_hot <= 1400 "n_cold+n_hot > 1400 exceeds the SB_STAGE-Seed-Band"
    @assert max(trials_cold, trials_hot, pilot_trials, diag_trials) < SEED_SPACING

    # Reference: discrete maximum crit + power there (as in certify_min_crit_staged).
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = pilot_trials)

    # Pilot (no proof obligation, separate seed band): candidate + hot region.
    pcs = collect(range(lo, hi; length = pilot_points))
    Ts_pilot = [sort!(collect_T(cfg, pcs[i]; n_trials = pilot_trials,
                      seed_offset = (SB_SEL + i) * SEED_SPACING)) for i in 1:pilot_points]
    tail_nominal = (lipschitz_delta / K) / (n_cold + n_hot)
    cand = _select_min_crit(pcs, Ts_pilot, pilot_trials, L, lo, hi, tail_nominal,
                            alpha_target)      # factor 1.0: targets the threshold exactly

    # Hot region: pilot points whose probit alpha (with continuity correction)
    # are at most hot_margin_probit below the pilot maximum.
    counts_p = _counts_gt(Ts_pilot, cand)
    gp = [quantile(Normal(), max(c, 0.5) / (pilot_trials + 1)) for c in counts_p]
    gmax = maximum(gp)
    hot_idx = findall(g -> g >= gmax - hot_margin_probit, gp)
    pad = hot_pad_cells * (hi - lo) / (pilot_points - 1)
    hot_lo = max(lo, minimum(pcs[hot_idx]) - pad)
    hot_hi = min(hi, maximum(pcs[hot_idx]) + pad)

    # Final point set, budgets and delta weights, fixed from here on (V2, V4).
    centers = sort!(vcat(collect(range(lo, hi; length = n_cold)),
                         collect(range(hot_lo, hot_hi; length = n_hot))))
    n_total = length(centers)
    n_is    = [hot_lo <= c <= hot_hi ? trials_hot : trials_cold for c in centers]
    tails   = (lipschitz_delta / K) .* (n_is ./ sum(n_is))

    # Initial bracket as in certify_min_crit_staged.
    lo_c = min(crit_disc, cand)                 # bracket contains the stage-1 candidate
    hi_c = max(maximum(maximum(T) for T in Ts_pilot), cand)

    # K stages: stage 1 tests the pilot candidate, afterward bisection.
    best_crit = NaN; best_CERT = NaN; certified = false; used = 0
    crit_s = cand
    for s in 1:K
        used = s
        counts = Vector{Int}(undef, n_total)
        for i in 1:n_total
            T = collect_T(cfg, centers[i]; n_trials = n_is[i],
                          seed_offset = (SB_STAGE + s * 1500 + i) * SEED_SPACING)
            counts[i] = count(>(crit_s), T)
        end
        CERT_s = _cp_hull_weighted(centers, counts, n_is, tails, L, lo, hi)
        if CERT_s <= alpha_target
            certified = true
            if isnan(best_crit) || crit_s < best_crit
                best_crit = crit_s; best_CERT = CERT_s
            end
            hi_c = crit_s
        else
            lo_c = crit_s
        end
        crit_s = (lo_c + hi_c) / 2
    end
    if !certified
        best_crit = hi_c; best_CERT = 1.0       # honest failure (no certificate)
    end

    # Power/ENS at the certified crit (HA).
    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(ha)
        pw, en, _ = power_benefit(cfg, c, best_crit; n_trials = trials_hot,
                                  seed_offset = (SB_EXPL_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end

    # Diagnostics (no proof obligation): independent alpha remeasurement at the pilot argmax.
    counts_best = _counts_gt(Ts_pilot, best_crit)
    c_star = pcs[argmax(counts_best)]
    a_diag = alpha_of_c(cfg, c_star, best_crit; n_trials = diag_trials,
                        seed_offset = SB_DIAG * SEED_SPACING)

    total = pilot_points * pilot_trials + used * sum(n_is) +
            ha_pts * trials_hot + diag_trials
    return (crit_disc, minimum(pdisc), mean(enss), best_crit, best_CERT,
            certified, minimum(powers), c_star, a_diag, Float64(used),
            hi_c - lo_c, Float64(total), hot_lo, hot_hi, Float64(n_total))
end

################################################################################
# Research variant: cheap scan for the location of the alpha maximum at the
# discrete crit, without a certificate. Measures alpha(c) = P_c(T > crit_combined)
# on a grid that includes the three discrete nodes. is_boundary = true if the
# maximum lies at a boundary point (tolerance margin_frac * grid spacing).
# Purpose: find designs with a boundary maximum, in contrast to the interior
# maxima of the k = 1 designs. Keep n_scan and scan_trials small.
#
# Return value (Tuple, 7): (crit_disc, c_star, alpha_max, alpha_lo, alpha_hi,
#                        is_boundary01, margin_c)
################################################################################
function scan_alpha_curve(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_scan = 41, scan_trials = 8_000,
        ha_pts = 9, margin_frac = 1.0, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = scan_trials)
    cs = collect(range(lo, hi; length = n_scan))
    alphas = Vector{Float64}(undef, n_scan)
    for i in 1:n_scan
        alphas[i] = alpha_of_c(cfg, cs[i], crit_disc; n_trials = scan_trials,
                               seed_offset = (SB_SCAN + i) * SEED_SPACING)
    end
    js = argmax(alphas)
    c_star = cs[js]
    margin = margin_frac * (hi - lo) / (n_scan - 1)
    is_bnd = (c_star <= lo + margin) || (c_star >= hi - margin)
    return (crit_disc, c_star, alphas[js], alphas[1], alphas[end],
            is_bnd ? 1.0 : 0.0, min(c_star - lo, hi - c_star),
            minimum(pdisc), mean(edisc))
end

################################################################################
# As scan_alpha_curve, plus a precise estimate of alpha at c = 0 (own seed band,
# index 0, below CERT_SEED_STRIDE) and the distance of c* to the nearest of the
# three nodes {0, -kσ, +kσ} that the discrete calibration tests.
#
# Motivation: the discrete rule tests c = 0 and both boundaries. An interior
# maximum can deviate from its nearest node only as far as the sqrt(M)
# Lipschitz bound allows. If c* lies close to 0, alpha(0) is a good proxy for
# alpha_max. If it lies close to a boundary, the boundary value is the better
# proxy and alpha(0) alone would underestimate the inflation.
#
# Return value (Tuple, 10): (crit_disc, c_star, alpha_max, alpha_zero,
#   dist_c_star_to_nearest_node, frac_c_star_over_k, is_boundary01, margin_c,
#   power_disc, ens_disc)
################################################################################
function scan_alpha_curve_nodes(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_scan = 81, scan_trials = 20_000,
        zero_trials = scan_trials, margin_frac = 1.0, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = scan_trials)
    cs = collect(range(lo, hi; length = n_scan))
    alphas = Vector{Float64}(undef, n_scan)
    for i in 1:n_scan
        alphas[i] = alpha_of_c(cfg, cs[i], crit_disc; n_trials = scan_trials,
                               seed_offset = (SB_SCAN + i) * SEED_SPACING)
    end
    js = argmax(alphas)
    c_star = cs[js]
    alpha_zero = alpha_of_c(cfg, 0.0, crit_disc; n_trials = zero_trials,
                            seed_offset = SB_SCAN * SEED_SPACING)   # Index 0: separate band
    nodes = (0.0, -k * true_sigma, k * true_sigma)
    dist_node = minimum(abs(c_star - nd) for nd in nodes)
    frac_of_k = k > 0 ? abs(c_star) / (k * true_sigma) : 0.0
    margin = margin_frac * (hi - lo) / (n_scan - 1)
    is_bnd = (c_star <= lo + margin) || (c_star >= hi - margin)
    return (crit_disc, c_star, alphas[js], alpha_zero, dist_node, frac_of_k,
            is_bnd ? 1.0 : 0.0, min(c_star - lo, hi - c_star),
            minimum(pdisc), mean(edisc))
end

################################################################################
# Research variant: alpha curve with pointwise two-sided 95% Clopper-Pearson
# intervals (cp_interval). A point counts as conspicuous only if its lower limit
# exceeds alpha_target. With alpha(c) = alpha_target everywhere about 2.5% of
# lower limits exceed it by chance, so only a clearly higher rate is evidence of
# inflation. The largest alpha_hat is biased upward and is no fair candidate for
# the same test (the certificate handles that). This routine asks whether the
# curve as a whole shows a systematic pattern.
#
# Return value (tuple, 8): (crit_disc, cs, xs, alphas, ci_lo, ci_hi, pow_disc,
# ens_disc). cs, xs, alphas, ci_lo and ci_hi have length n_scan.
################################################################################
function scan_alpha_curve_ci(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, lipschitz_delta = 0.025, n_scan = 81, scan_trials = 20_000,
        ci_level = 0.95, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = lipschitz_delta, seed = seed)
    lo, hi = interval(cfg)
    _, crit_disc, pdisc, edisc = _discrete_maxcrit(cfg; num_trials = scan_trials)
    cs = collect(range(lo, hi; length = n_scan))
    xs = Vector{Int}(undef, n_scan)
    alphas = Vector{Float64}(undef, n_scan)
    ci_lo = Vector{Float64}(undef, n_scan)
    ci_hi = Vector{Float64}(undef, n_scan)
    for i in 1:n_scan
        T = collect_T(cfg, cs[i]; n_trials = scan_trials,
                      seed_offset = (SB_SCAN + i) * SEED_SPACING)
        xs[i] = count(>(crit_disc), T)
        alphas[i] = xs[i] / scan_trials
        ci_lo[i], ci_hi[i] = cp_interval(xs[i], scan_trials, ci_level)
    end
    return (crit_disc, cs, xs, alphas, ci_lo, ci_hi, minimum(pdisc), mean(edisc))
end

################################################################################
# Research variant: crit only from the two boundary points ±kσ, without the
# centre 0. This shortcut would be valid if alpha(c) were monotone (then the
# maximum over [-kσ, kσ] lies at a boundary). Reference for the question whether
# the certificate costs anything when monotonicity holds, compared with
# discrete_maxcrit_objective (three nodes including 0).
################################################################################
function _boundary_maxcrit(cfg::Config; num_trials::Int)
    sig = cfg.true_sigma; k = cfg.k
    centers = [-k * sig, k * sig]
    crits = Float64[]
    for (j, c) in enumerate(centers)
        q, _ = q_of_c(cfg, c; n_trials = num_trials,
                      seed_offset = (SB_BND_H + j) * SEED_SPACING, n_boot = 0)
        push!(crits, q)
    end
    worse_edge = centers[argmax(crits)]
    crit_combined = maximum(crits)
    powers = Float64[]; enss = Float64[]
    for (j, c) in enumerate(centers)
        pw, en, _ = power_benefit(cfg, c, crit_combined; n_trials = num_trials,
                                  seed_offset = (SB_BND_P + j) * SEED_SPACING)
        push!(powers, pw); push!(enss, en)
    end
    return centers, crit_combined, powers, enss, worse_edge
end

# Python interface: (crit_boundary, min_power, mean_ens, worse_edge)
function boundary_maxcrit_objective(mu, N, tp, k, ess_2;
        ess_1 = 2, Tsize = 140, run_in = 140, true_sigma = 0.9, alpha_target = 0.025,
        true_gap = 0.5, num_trials = 20_000, seed = 1)
    cfg = _build_cfg(mu, N, tp, k, ess_2; ess_1 = ess_1, Tsize = Tsize, run_in = run_in,
                     true_sigma = true_sigma, alpha_target = alpha_target,
                     true_gap = true_gap, lipschitz_delta = 0.025, seed = seed)
    _, crit_combined, powers, enss, worse_edge = _boundary_maxcrit(cfg; num_trials = num_trials)
    return (crit_combined, minimum(powers), mean(enss), worse_edge)
end
