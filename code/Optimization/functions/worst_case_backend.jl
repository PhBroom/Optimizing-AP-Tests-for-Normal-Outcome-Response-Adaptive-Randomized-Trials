################################################################################
# worst_case_backend.jl
#
# Worst-case alpha over the null shift c in [-k*sigma, +k*sigma] (unknown
# variance, NIG). Included by certification.jl. Here c is the null shift on the
# outcome scale (c = u*sigma), not the tuning parameter.
#
# Motivation: alpha(c), the type I error as a function of the true null shift
# from the calibration centre, is not monotone under unknown variance and is
# typically unimodal with an interior maximum. A critical value taken only over
# the discrete centres {0, ±k*sigma} (crit_method = "max") can miss the interior
# worst case and so underestimate alpha.
#
# Idea: maximize the AP-test quantile q(c) = quantile_{1-alpha}(T | c) over c.
# crit* = sup_c q(c) is then the smallest single threshold with
# alpha(c) <= alpha_target on the whole interval. Optimization and MC error
# prevent exact control, so the residual error is quantified.
#
# Boundary anchoring: the anchors {-k*sigma, 0, +k*sigma} are always evaluated
# at high n. An interior point replaces the boundary only if it is better beyond
# MC noise.
#
# Primitive: collect_T(c, c) via _run_trial_batch_ap (functions/misspec_sim.jl).
#
# Four maximizers (each returns an OptTrace for plotting):
#   opt_grid       - dense grid (reference)
#   opt_gp_bo      - GP Bayesian optimization with UCB
#   opt_lipschitz  - Piyavskii-Shubert search (heuristic envelope)
#   opt_golden     - golden-section search under unimodality (cheapest)
################################################################################

include(joinpath(@__DIR__, "misspec_sim.jl"))

using LinearAlgebra
using Distributions, Statistics, Random, StableRNGs, Printf

# Seed spacing between two evaluations (no seed overlap while
# n_trials < SEED_SPACING).
const SEED_SPACING = 500_000

# NaN -> 0 (noise aggregation when an MCSE is missing).
@inline _nz(x::Float64) = isnan(x) ? 0.0 : x

################################################################################
# Configuration (scenario and solver budget)
################################################################################

# Include guard: Julia cannot redefine a struct (without Revise.jl). When the
# file is run again block by block in the REPL, an unguarded `struct` fails
# with "invalid redefinition of constant". Functions below may be redefined.
if !@isdefined(Config)
Base.@kwdef mutable struct Config
    # -- Scenario --
    true_mu::Float64     = 0.0
    true_sigma::Float64  = 0.9
    true_gap::Float64    = 0.5     # HA effect: mu1 = c - true_gap (arm 1 better)
    Tsize::Int           = 140
    run_in::Int          = 140
    N_init::Int          = 4
    tp::Float64          = 1.0
    tpp::Int             = 0
    decreasing::Bool     = true
    alpha_level::Float64 = 0.025
    mu_prior::Float64    = 0.0
    ess_1::Int           = 2       # treatment-arm prior ESS
    ess_2::Int           = 3       # control-arm prior ESS
    # -- control interval:  c in [-k*sigma, +k*sigma] --
    k::Float64           = 3.0
    # -- MC budget --
    n_trials::Int        = 20_000  # interior evaluations
    n_trials_anchor::Int = 50_000  # boundary anchors / final remeasurement (high n)
    n_boot::Int          = 400     # bootstrap replicates for the quantile MCSE
    seed_base::Int       = 42_000
    # -- decision rule and error quantification --
    delta::Float64       = 0.05    # -> z_{1-delta} (one-sided)
end
end # !@isdefined(Config)

interval(cfg::Config) = (-cfg.k * cfg.true_sigma, cfg.k * cfg.true_sigma)
zscore(cfg::Config)   = quantile(Normal(), 1 - cfg.delta)

function make_priors(cfg::Config)
    p1 = nig_posterior_match(cfg.ess_1, cfg.true_mu, cfg.true_sigma^2)
    p2 = nig_posterior_match(cfg.ess_2, cfg.true_mu, cfg.true_sigma^2)
    par_1 = (V = p1.V, a = p1.a, m = cfg.mu_prior, b = p1.b)
    par_2 = (V = p2.V, a = p2.a, m = cfg.mu_prior, b = p2.b)
    return par_1, par_2
end

################################################################################
# Core primitive: distribution of T under H0 at center c (both arms = c)
################################################################################

# Core: AP statistic T AND allocation count n1 for arbitrary true means (mu1, mu2).
function _run_ap(cfg::Config, mu1::Float64, mu2::Float64; n_trials::Int, seed_offset::Int)
    par_1, par_2 = make_priors(cfg)
    # Local scalars, so the pmap closure sent to the workers holds only
    # primitive types (Config is not defined @everywhere).
    _ts, _sig = cfg.Tsize, cfg.true_sigma
    _tp, _ni, _ri, _tpp, _dec = cfg.tp, cfg.N_init, cfg.run_in, cfg.tpp, cfg.decreasing
    bs = max(1, ceil(Int, n_trials / (4 * max(1, nworkers()))))
    seeds = collect((cfg.seed_base + seed_offset + 1):(cfg.seed_base + seed_offset + n_trials))
    batches = _make_batches(seeds, bs)
    results = pmap(batches) do batch
        _run_trial_batch_ap(batch, _ts, mu1, mu2, _sig, par_1, par_2,
                            _tp, _ni, _ri, _tpp, _dec)
    end
    T = Float64[]; N1 = Int[]
    for (r, n1) in results
        append!(T, r); append!(N1, n1)
    end
    return T, N1
end

# H0 (both arms = c): only the T-distribution.
collect_T(cfg::Config, c::Float64; n_trials::Int, seed_offset::Int) =
    _run_ap(cfg, c, c; n_trials = n_trials, seed_offset = seed_offset)[1]

# HA at centre c: power (share of T > crit) and E[n1], the expected number of
# patients on arm 1. decreasing = true means smaller outcomes are better, so
# treatment arm 1 has mu1 = c - true_gap and is the better arm, control arm 2
# has c. E[n1] / Tsize is p* (0.5 under equal allocation).
function power_benefit(cfg::Config, c::Float64, crit::Float64; n_trials::Int, seed_offset::Int)
    T, N1 = _run_ap(cfg, c - cfg.true_gap, c; n_trials = n_trials, seed_offset = seed_offset)
    power = mean(T .> crit)
    ens   = mean(N1)
    return power, ens, ens / cfg.Tsize
end

# q(c) = (1-alpha) quantile of T plus bootstrap MCSE of the quantile.
function q_of_c(cfg::Config, c::Float64; n_trials::Int, seed_offset::Int, n_boot::Int)
    T = collect_T(cfg, c; n_trials = n_trials, seed_offset = seed_offset)
    p = 1 - cfg.alpha_level
    q = quantile(T, p)
    mcse = NaN
    if n_boot > 0
        rng = StableRNG(cfg.seed_base + seed_offset + 777)
        nT  = length(T)
        bq  = Vector{Float64}(undef, n_boot)
        for b in 1:n_boot
            idx   = rand(rng, 1:nT, nT)
            bq[b] = quantile(T[idx], p)
        end
        mcse = std(bq)
    end
    return q, mcse
end

# Realized alpha at fixed threshold crit (diagnostic curve).
function alpha_of_c(cfg::Config, c::Float64, crit::Float64; n_trials::Int, seed_offset::Int)
    T = collect_T(cfg, c; n_trials = n_trials, seed_offset = seed_offset)
    return mean(T .> crit)
end

# Dense reference: q(c) with MCSE bands and alpha(c) at crit0 = q(0).
function reference_curve(cfg::Config; n_grid::Int = 41,
                         n_trials::Int = cfg.n_trials, n_boot::Int = cfg.n_boot)
    lo, hi = interval(cfg)
    cs     = collect(range(lo, hi; length = n_grid))
    qs     = similar(cs)
    mcses  = similar(cs)
    for (i, c) in enumerate(cs)
        q, mc    = q_of_c(cfg, c; n_trials = n_trials, seed_offset = i * SEED_SPACING, n_boot = n_boot)
        qs[i]    = q
        mcses[i] = mc
    end
    crit0, _ = q_of_c(cfg, 0.0; n_trials = cfg.n_trials_anchor, seed_offset = 0, n_boot = 0)
    alphas   = [alpha_of_c(cfg, c, crit0; n_trials = n_trials, seed_offset = (2000 + i) * SEED_SPACING)
                for (i, c) in enumerate(cs)]
    return (cs = cs, qs = qs, mcses = mcses, alphas = alphas, crit0 = crit0)
end

# Estimate the Lipschitz constant: max |dq/dc| on a coarse grid, inflated.
# (Reference KV bound: |d alpha / dk| <= sqrt(alpha(1-alpha)*M), M=Tsize-1.)
function estimate_lipschitz(cfg::Config; n_coarse::Int = 11, inflate::Float64 = 1.5)
    lo, hi = interval(cfg)
    cs = collect(range(lo, hi; length = n_coarse))
    qs = [q_of_c(cfg, c; n_trials = cfg.n_trials, seed_offset = (3000 + i) * SEED_SPACING, n_boot = 0)[1]
          for (i, c) in enumerate(cs)]
    slopes = abs.(diff(qs) ./ diff(cs))
    return inflate * maximum(slopes)
end

################################################################################
# Minimal 1-D Gaussian process (RBF, heteroskedastic noise), implemented locally
################################################################################

if !@isdefined(GP1D)
struct GP1D
    xs::Vector{Float64}
    ymean::Float64
    ell::Float64
    sf2::Float64
    L::LowerTriangular{Float64, Matrix{Float64}}
    alpha::Vector{Float64}
end
end # !@isdefined(GP1D)

@inline _rbf(a, b, ell, sf2) = sf2 * exp(-0.5 * ((a - b) / ell)^2)

function gp_fit(xs::AbstractVector, ys::AbstractVector, noise2::AbstractVector;
                ell::Float64, sf2::Float64)
    n     = length(xs)
    ymean = mean(ys)
    yc    = ys .- ymean
    K     = [_rbf(xs[i], xs[j], ell, sf2) for i in 1:n, j in 1:n]
    @inbounds for i in 1:n
        K[i, i] += noise2[i] + 1e-10
    end
    C     = cholesky(Symmetric(K))
    alpha = C \ yc
    return GP1D(collect(float.(xs)), ymean, ell, sf2, C.L, alpha)
end

function gp_predict(gp::GP1D, xstar::AbstractVector)
    n   = length(gp.xs)
    m   = length(xstar)
    mu  = Vector{Float64}(undef, m)
    sd  = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        ks    = [_rbf(gp.xs[i], xstar[j], gp.ell, gp.sf2) for i in 1:n]
        mu[j] = gp.ymean + dot(ks, gp.alpha)
        v     = gp.L \ ks
        sd[j] = sqrt(max(gp.sf2 - dot(v, v), 0.0))
    end
    return mu, sd
end

################################################################################
# Optimization trace (for the iteration plots)
################################################################################

# One surrogate/envelope snapshot per iteration (GP: mean/std/acq, Lipschitz:
# envelope in `mean` and `acq`, std=0).
if !@isdefined(Snapshot)
struct Snapshot
    grid::Vector{Float64}
    mean::Vector{Float64}
    std::Vector{Float64}
    acq::Vector{Float64}
end
end # !@isdefined(Snapshot)

if !@isdefined(OptTrace)
Base.@kwdef mutable struct OptTrace
    method::Symbol
    cfg::Config
    # evaluation history (in order)
    cs::Vector{Float64}         = Float64[]
    qs::Vector{Float64}         = Float64[]
    mcses::Vector{Float64}      = Float64[]
    is_anchor::Vector{Bool}     = Bool[]
    # per-iteration snapshots (empty for grid and golden)
    snapshots::Vector{Snapshot} = Snapshot[]
    running_best::Vector{Float64}  = Float64[]
    running_upper::Vector{Float64} = Float64[]
    # result
    q_bnd::Float64        = NaN
    q_int::Float64        = NaN
    mcse_int::Float64     = NaN
    mcse_bnd::Float64     = NaN
    c_int::Float64        = NaN
    # Alpha scale for the boundary-vs-interior decision (realized alpha at the interior
    # worst-case point UNDER the boundary threshold crit_bnd):
    alpha_int::Float64    = NaN     # P_{c_int}(T > crit_bnd)
    se_alpha_int::Float64 = NaN     # its binomial MC error
    alpha_int_lb::Float64 = NaN     # lower one-sided (1-delta) bound
    decision::Symbol      = :unset
    crit_final::Float64   = NaN
    argmax_final::Float64 = NaN
    U_delta::Float64      = NaN
    # Operating point at the worst-case center (HA against crit_final)
    power_wc::Float64     = NaN     # power at the worst-case centre
    ens_wc::Float64       = NaN     # expected number of patients on arm 1, E[n1]
    ens_frac_wc::Float64  = NaN     # E[n1] / Tsize
    n_evals::Int          = 0
    seconds::Float64      = NaN
end
end # !@isdefined(OptTrace)

# Counter-bound evaluator: returns (q, mcse) and records it in the trace.
function _make_evaluator(cfg::Config, tr::OptTrace, counter::Base.RefValue{Int})
    return function (c::Float64; anchor::Bool = false, record::Bool = true)
        counter[] += 1
        nt = anchor ? cfg.n_trials_anchor : cfg.n_trials
        q, mc = q_of_c(cfg, c; n_trials = nt, seed_offset = counter[] * SEED_SPACING, n_boot = cfg.n_boot)
        if record
            push!(tr.cs, c); push!(tr.qs, q); push!(tr.mcses, mc); push!(tr.is_anchor, anchor)
        end
        return q, mc
    end
end

# Boundary-vs-interior decision and error quantification. Measures the best anchor and
# finally remeasures the best interior point at high n.
function finalize_trace!(tr::OptTrace; U_from::Float64 = NaN)
    cfg = tr.cfg
    z   = zscore(cfg)
    anch = tr.is_anchor
    intr = .!anch

    # Best anchor (remeasured at high n). Seed offsets are SEED_SPACING apart
    # (> n_trials_anchor), so q_bnd and q_int have independent MC noise and the
    # boundary/interior decision is not correlated.
    ac    = tr.cs[anch]
    aq    = tr.qs[anch]
    c_bnd = ac[argmax(aq)]
    q_bnd, mcse_bnd = q_of_c(cfg, c_bnd; n_trials = cfg.n_trials_anchor, seed_offset = 990 * SEED_SPACING, n_boot = cfg.n_boot)

    # Best interior point (remeasured at high n, with MCSE)
    if any(intr)
        ic    = tr.cs[intr]
        iq    = tr.qs[intr]
        c_int = ic[argmax(iq)]
        q_int, mcse_int = q_of_c(cfg, c_int; n_trials = cfg.n_trials_anchor, seed_offset = 992 * SEED_SPACING, n_boot = cfg.n_boot)
    else
        c_int = NaN; q_int = -Inf; mcse_int = 0.0
    end

    tr.q_bnd = q_bnd; tr.q_int = q_int; tr.mcse_int = mcse_int; tr.mcse_bnd = mcse_bnd; tr.c_int = c_int

    # ── Boundary vs interior on the alpha scale ─────────────────────────────
    # The empirical boundary quantile gives the threshold crit_bnd = q_bnd. The
    # question is whether alpha control fails at the best interior point under
    # this threshold:
    #   alpha_int = P_{c_int}(T > crit_bnd)   (fresh, independent sample),
    #   binomial MC error se = sqrt(a(1-a)/n), one-sided (1-delta) bound.
    # The interior wins if alpha_int - z*se exceeds the nominal alpha_level.
    if any(intr)
        a_int = alpha_of_c(cfg, c_int, q_bnd; n_trials = cfg.n_trials_anchor,
                           seed_offset = 993 * SEED_SPACING)
        se_a  = sqrt(max(a_int * (1 - a_int), 0.0) / cfg.n_trials_anchor)
    else
        a_int = 0.0; se_a = 0.0
    end
    a_lb = a_int - z * se_a
    tr.alpha_int = a_int; tr.se_alpha_int = se_a; tr.alpha_int_lb = a_lb

    if a_lb > cfg.alpha_level
        tr.decision     = :interior
        tr.crit_final   = q_int       # recalibration: alpha at the interior WC = nominal
        tr.argmax_final = c_int
    else
        tr.decision     = :boundary
        tr.crit_final   = q_bnd
        tr.argmax_final = c_bnd
    end
    # Upper confidence bound on sup q: method-specific bound, but never
    # below the (exact) boundary value.
    tr.U_delta = isnan(U_from) ? max(q_bnd, q_int) : max(U_from, q_bnd)

    # Operating point AT the worst-case center: power + patient benefit under HA,
    # tested against the selected threshold crit_final.
    pw, en, enf = power_benefit(cfg, tr.argmax_final, tr.crit_final;
                                n_trials = cfg.n_trials_anchor, seed_offset = 994 * SEED_SPACING)
    tr.power_wc = pw; tr.ens_wc = en; tr.ens_frac_wc = enf
    return tr
end

################################################################################
# M1: dense grid (reference)
################################################################################

function opt_grid(cfg::Config; n_grid::Int = 21)
    t0 = time()
    lo, hi = interval(cfg)
    tr = OptTrace(method = :grid, cfg = cfg)
    cnt = Ref(0)
    ev  = _make_evaluator(cfg, tr, cnt)

    # Anchors first (high n)
    for c in (lo, 0.0, hi)
        ev(c; anchor = true)
    end
    # Interior grid points (excluding the three anchors)
    grid = collect(range(lo, hi; length = n_grid))
    interior_pts = [c for c in grid if !(c ≈ lo || c ≈ hi || c ≈ 0.0)]
    for c in interior_pts
        q, _ = ev(c; anchor = false)
        push!(tr.running_best, maximum(tr.qs))
    end

    Lhat = estimate_lipschitz(cfg)
    dx   = length(interior_pts) > 1 ? (hi - lo) / (n_grid - 1) : (hi - lo)
    z    = zscore(cfg)
    cover = Lhat * dx / 2
    # coverage bound: max_i (q_i + z*mcse_i) + L*dx/2
    U = maximum(tr.qs .+ z .* replace(tr.mcses, NaN => 0.0)) + cover
    tr.running_upper = fill(U, length(tr.running_best))

    finalize_trace!(tr; U_from = U)
    tr.n_evals = cnt[]; tr.seconds = time() - t0
    return tr
end

################################################################################
# M2: GP Bayesian optimization (UCB)
################################################################################

function opt_gp_bo(cfg::Config; n_init::Int = 2, n_iter::Int = 20,
                   ell::Float64 = cfg.true_sigma, beta::Float64 = 2.0, n_grid::Int = 400)
    t0 = time()
    lo, hi = interval(cfg)
    z  = zscore(cfg)
    tr = OptTrace(method = :gp_bo, cfg = cfg)
    cnt = Ref(0)
    ev  = _make_evaluator(cfg, tr, cnt)

    # anchors and a few interior starting points
    for c in (lo, 0.0, hi)
        ev(c; anchor = true)
    end
    for c in range(lo, hi; length = n_init + 2)[2:end-1]
        ev(Float64(c); anchor = false)
    end

    grid = collect(range(lo, hi; length = n_grid))
    for it in 1:n_iter
        sf2 = max(var(tr.qs), 1e-6)
        n2  = (replace(tr.mcses, NaN => 0.0)) .^ 2
        gp  = gp_fit(tr.cs, tr.qs, n2; ell = ell, sf2 = sf2)
        mu, sd = gp_predict(gp, grid)
        acq = mu .+ beta .* sd                      # UCB
        push!(tr.snapshots, Snapshot(grid, mu, sd, acq))
        push!(tr.running_upper, maximum(mu .+ z .* sd))   # maximum pointwise GP upper estimate

        cnext = grid[argmax(acq)]
        ev(cnext; anchor = false)
        push!(tr.running_best, maximum(tr.qs))
    end

    finalize_trace!(tr; U_from = tr.running_upper[end])
    tr.n_evals = cnt[]; tr.seconds = time() - t0
    return tr
end

################################################################################
# M3: Lipschitz, Piyavskii-Shubert search (heuristic envelope)
################################################################################

function opt_lipschitz(cfg::Config; n_iter::Int = 20, L::Union{Nothing,Float64} = nothing, n_grid::Int = 800)
    t0 = time()
    lo, hi = interval(cfg)
    z  = zscore(cfg)
    tr = OptTrace(method = :lipschitz, cfg = cfg)
    cnt = Ref(0)
    ev  = _make_evaluator(cfg, tr, cnt)

    for c in (lo, 0.0, hi)
        ev(c; anchor = true)
    end
    Lhat = L === nothing ? estimate_lipschitz(cfg) : L

    grid = collect(range(lo, hi; length = n_grid))
    for it in 1:n_iter
        # optimistic (raised) values for MC noise
        raised = tr.qs .+ z .* replace(tr.mcses, NaN => 0.0)
        # upper envelope U(x) = min_i (raised_i + L*|x - x_i|)
        Uvals = [minimum(raised .+ Lhat .* abs.(x .- tr.cs)) for x in grid]
        push!(tr.snapshots, Snapshot(grid, Uvals, zeros(length(grid)), Uvals))
        push!(tr.running_upper, maximum(Uvals))

        cnext = grid[argmax(Uvals)]
        ev(cnext; anchor = false)
        push!(tr.running_best, maximum(tr.qs))
    end

    finalize_trace!(tr; U_from = tr.running_upper[end])
    tr.n_evals = cnt[]; tr.seconds = time() - t0
    return tr
end

################################################################################
# M4: golden-section search (maximization under unimodality)
################################################################################

function opt_golden(cfg::Config; n_iter::Int = 15)
    t0 = time()
    lo, hi = interval(cfg)
    tr = OptTrace(method = :golden, cfg = cfg)
    cnt = Ref(0)
    ev  = _make_evaluator(cfg, tr, cnt)

    for c in (lo, 0.0, hi)
        ev(c; anchor = true)
    end

    g  = (sqrt(5.0) - 1) / 2          # ~0.618
    a, b = lo, hi
    c1 = b - g * (b - a); f1, _ = ev(c1; anchor = false)
    c2 = a + g * (b - a); f2, _ = ev(c2; anchor = false)
    push!(tr.running_best, maximum(tr.qs)); push!(tr.running_upper, NaN)

    for it in 1:n_iter
        if f1 < f2                    # maximum in the right subinterval
            a = c1
            c1, f1 = c2, f2
            c2 = a + g * (b - a); f2, _ = ev(c2; anchor = false)
        else
            b = c2
            c2, f2 = c1, f1
            c1 = b - g * (b - a); f1, _ = ev(c1; anchor = false)
        end
        push!(tr.running_best, maximum(tr.qs)); push!(tr.running_upper, NaN)
    end

    finalize_trace!(tr; U_from = NaN)  # only a weak bound (bracket)
    tr.n_evals = cnt[]; tr.seconds = time() - t0
    return tr
end

################################################################################
# Short summary of a trace (console, DataFrame)
################################################################################

function summarize(tr::OptTrace)
    return (method = String(tr.method),
            decision = String(tr.decision),
            crit_final = tr.crit_final,
            argmax_final = tr.argmax_final,
            q_bnd = tr.q_bnd,
            q_int = tr.q_int,
            alpha_int = tr.alpha_int,
            se_alpha_int = tr.se_alpha_int,
            alpha_int_lb = tr.alpha_int_lb,
            mcse_int = tr.mcse_int,
            U_delta = tr.U_delta,
            power_wc = tr.power_wc,
            ens_wc = tr.ens_wc,
            ens_frac_wc = tr.ens_frac_wc,
            n_evals = tr.n_evals,
            seconds = round(tr.seconds; digits = 2))
end

################################################################################
# Full scenario and design configuration (CSV, console, plots)
################################################################################

# All relevant simulation variables as a flat NamedTuple (for CSV columns).
function config_record(cfg::Config)
    lo, hi = interval(cfg)
    return (true_mu         = cfg.true_mu,
            true_sigma      = cfg.true_sigma,
            true_gap        = cfg.true_gap,        # HA effect: mu1 = c - true_gap
            Tsize           = cfg.Tsize,
            run_in          = cfg.run_in,
            N_init          = cfg.N_init,          # initial block allocation
            tp              = cfg.tp,              # Thall-Wathen tuning parameter c
            tpp             = cfg.tpp,             # TS posterior variant
            decreasing      = cfg.decreasing,
            alpha_level     = cfg.alpha_level,
            crit_quantile   = 1 - cfg.alpha_level,
            mu_prior        = cfg.mu_prior,
            ess_1           = cfg.ess_1,           # treatment prior ESS
            ess_2           = cfg.ess_2,           # control prior ESS
            k               = cfg.k,               # interval half-width in sigma
            c_lo            = lo,
            c_hi            = hi,
            n_trials        = cfg.n_trials,
            n_trials_anchor = cfg.n_trials_anchor,
            n_boot          = cfg.n_boot,
            seed_base       = cfg.seed_base,
            delta           = cfg.delta,
            z_delta         = zscore(cfg))
end

# Human-readable representation of the complete configuration.
function describe_config(cfg::Config; io::IO = stdout)
    lo, hi = interval(cfg)
    burnin_note = "  (T: log-odds of the final allocation probability)"
    println(io, "┌─ Scenario/design configuration (UNV / AP test) ───────────────")
    @printf(io, "│ Trial:    Tsize=%d   run_in=%d   N_init=%d%s\n",
            cfg.Tsize, cfg.run_in, cfg.N_init, burnin_note)
    @printf(io, "│ Thompson: tp(Thall-Wathen c)=%.4g   tpp=%d   decreasing=%s\n",
            cfg.tp, cfg.tpp, cfg.decreasing)
    @printf(io, "│ Test:     alpha_level=%.4g   crit = %.4g quantile of T\n",
            cfg.alpha_level, 1 - cfg.alpha_level)
    @printf(io, "│ Truth:    true_mu=%.4g   true_sigma=%.4g   HA effect true_gap=%.4g (mu1=c-gap)\n",
            cfg.true_mu, cfg.true_sigma, cfg.true_gap)
    @printf(io, "│ Prior:    ESS_1(treatment)=%d   ESS_0(control)=%d   mu_prior=%.4g\n",
            cfg.ess_1, cfg.ess_2, cfg.mu_prior)
    @printf(io, "│ Interval: c in [%.3f, %.3f]   (k=%.3g * sigma)\n", lo, hi, cfg.k)
    @printf(io, "│ MC:       n_trials=%d   n_trials_anchor=%d   n_boot=%d   seed_base=%d\n",
            cfg.n_trials, cfg.n_trials_anchor, cfg.n_boot, cfg.seed_base)
    @printf(io, "│ Error:    delta=%.3g   -> z=%.3f (one-sided)\n", cfg.delta, zscore(cfg))
    println(io, "└───────────────────────────────────────────────────────────────")
    return nothing
end

# Operating point at the worst-case centre: power and E[n1] on separate lines.
function describe_worstcase(tr::OptTrace; io::IO = stdout)
    cfg = tr.cfg
    @printf(io, "%-10s | Worst-Case c*=%+.3f  crit=%.4f  (%s)\n",
            String(tr.method), tr.argmax_final, tr.crit_final, String(tr.decision))
    @printf(io, "           | Power @ c* (HA: mu1=c*-%.3g) . . . = %.4f\n",
            cfg.true_gap, tr.power_wc)
    @printf(io, "           | Arm 1 E[n1] @ c* . . . . . . . . = %.1f of %d  (%.1f%%, equal allocation 50%%)\n",
            tr.ens_wc, cfg.Tsize, 100 * tr.ens_frac_wc)
    return nothing
end

# Compact one-line summary (plot titles).
function config_string(cfg::Config)
    return @sprintf("ESS(%d,%d) k=%.3g | Tsize=%d run_in=%d N_init=%d tp=%.3g tpp=%d dec=%s | mu0=%.3g sig=%.3g alpha=%.3g | n=%d/%d",
                    cfg.ess_1, cfg.ess_2, cfg.k, cfg.Tsize, cfg.run_in, cfg.N_init,
                    cfg.tp, cfg.tpp, cfg.decreasing, cfg.mu_prior, cfg.true_sigma,
                    cfg.alpha_level, cfg.n_trials, cfg.n_trials_anchor)
end
