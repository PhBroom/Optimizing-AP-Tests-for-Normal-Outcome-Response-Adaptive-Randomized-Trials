################################################################################
# render_scengrid.jl: alpha(u) sweep for one scenario of the broad simulation
#                        study, at the study's own critical value
#
# WHAT THIS IS (and how it differs from render_certgrid.jl)
#   render_certgrid.jl sweeps a design taken from the certification grid
#   (Optimization/results/delivered/method_comparison_ap.csv) against one of the
#   two thresholds stored in that file. A cell of the BROAD SIMULATION STUDY has
#   no such row: it is defined by its four scenario parameters (tp, m, ESS_0,
#   N_init) alone, and the study calibrates the AP test at a single centre:
#
#     allo_critical_value = quantile(allocation_prob_H0, 1 - alpha_level)
#     (simulation_studies/functions/functions_unkv_new_new.jl,
#      run_multiple_trials_all_tests_dist_faster_2)
#
#   i.e. the (1-alpha) quantile of the H0 statistic at the assumed null centre
#   c = 0. This script reproduces exactly that rule and then measures
#
#     alpha(u) = P_{c = u*sigma}(T > q),   q = (1-alpha) quantile of T at c = 0,
#
#   over a grid of u on samples independent of the one that fixed q. alpha(0)
#   sits at the nominal level up to Monte Carlo error, and the curve shows how
#   far the realized type I error drifts once the true common null moves away
#   from the calibration centre: the deviation picture for one study scenario.
#
# BACKEND IDENTITY
#   The script includes Optimization/functions/certification.jl (-> worst_case_
#   backend.jl -> misspec_sim.jl) and builds its Config with the pipeline's own
#   _build_cfg. The AP statistic and the design construction are therefore
#   bit-identical to the certified renderers and to render_apstat.jl, and the
#   study cell maps onto the Config without a second AP backend:
#
#     study cell                       Config
#     ----------------------------------------------------------------
#     m       (prior location m_0,i)   mu_prior   (both arms, make_priors puts
#                                                 mu_prior on par_1 and par_2,
#                                                 which is the study's
#                                                 treatment_prior_shift = 0)
#     N_init  (burn-in)                N_init     (rounded to even >= 2, every
#                                                 N_init in the delivered study
#                                                 grids is already even)
#     tp      (Thall-Wathen c)         tp
#     ESS_0   (control prior ESS)      ess_2      (ess_1 = 2, as in the study)
#     fixed:  Tsize = 140, run_in = 140, true_sigma = 0.9, alpha = 0.025,
#             tpp = 0, decreasing = true  (Config defaults / arguments below)
#
#   cfg.k plays no role here: it only defines interval(cfg), which this sweep
#   does not use. It is set to U_MAX so the Config documents the swept range.
#
# SEED DISCIPLINE (assumption V3 of the certificate)
#   _build_cfg sets seed_base = seed * CERT_SEED_STRIDE, so different `seed`
#   values can never overlap. Within one run this script occupies two bands only:
#   SB_CRIT for the calibration sample and SB_SWEEP + i for the grid points.
#   Both differ from the band render_certgrid.jl uses (1000 + i) and lie below
#   every band certification.jl reserves (>= 5000), so a scenario sweep is an
#   INDEPENDENT measurement, never a replay of another renderer's sample.
#
# UNITS
#   u is the standardised common-null shift in sigma units, the backend works in
#   c = u * sigma. u = 0 is the calibration centre.
#
# RUN (standalone, no arguments -> uses the constants below)
#   julia code/shiny_app/experiments/render_scengrid.jl        # from the repo root
#
# RUN (as called by the Shiny app, arguments 6..10 optional, left to right)
#   julia render_scengrid.jl <tp> <m> <ess2> <N_init> <outpath.csv> \
#         [seed] [u_max] [u_step] [num_trials] [crit_trials]
#
# OUTPUT: CSV with one row per grid point and the columns
#   u, c, alpha_hat, num_trials, is_calib, crit_ref, crit_trials, alpha_target,
#   tp, m, prior_ess_2, N_init, true_sigma, Tsize, run_in
#   (the per-scenario scalars are repeated on every row so R needs to read only
#   one file. N_init is the EFFECTIVE, even value the simulation ran with.)
#   Exit code 0 = ok, the last stdout line is the output path.
################################################################################

# ---- Parameters (CLI arguments override these, see main() below) -------------

const TP_CELL     = 1.0        # Thall-Wathen tuning c of the study cell
const M_CELL      = 0.0        # prior location m_{0,i} of the study cell
const ESS2_CELL   = 5          # control-arm prior ESS (study column `n`)
const NINIT_CELL  = 4          # burn-in N_init of the study cell
const SWEEP_SEED  = 1          # seed_base block of this sweep
const U_MAX       = 1.0        # sweep half-width in sigma (one standard deviation
                               # to each side, the app passes its own value)
const U_STEP      = 0.1        # grid step in sigma
const NUM_TRIALS  = 10_000     # H0 replications per grid point
const CRIT_TRIALS = 50_000     # H0 replications for the calibration at u = 0
                               # (the study calibrates on 50_000 trials)
const OUT_PATH    = joinpath(@__DIR__, "..", "results", "figures",
                             "ap_scengrid_default.csv")

# Fixed study frame (simulate_prior_differences_unkv_tp.jl / _burn_in.jl).
const ESS1        = 2          # treatment-arm prior ESS
const TSIZE       = 140
const RUN_IN      = 140
const TRUE_SIGMA  = 0.9
const ALPHA_LEVEL = 0.025
const TRUE_GAP    = 0.5        # HA effect size, unused by an H0-only sweep

# Seed bands (multipliers of SEED_SPACING) inside this run's seed_base block.
# Disjoint from each other, from render_certgrid.jl (1000 + i) and from every
# band certification.jl occupies (SB_CERT = 5000 upwards).
const SB_CRIT     = 1_500      # calibration sample at u = 0
const SB_SWEEP    = 2_000      # grid points (SB_SWEEP + i)

ENV["JULIA_NUM_WORKERS"] = get(ENV, "JULIA_NUM_WORKERS", "8")

const CERT_JL = joinpath(@__DIR__, "..", "..", "Optimization", "functions",
                         "certification.jl")
include(CERT_JL)

using Statistics

# ---- Sweep -------------------------------------------------------------------

# Grid in sigma units. The calibration centre u = 0 is forced into the grid so
# it is hit exactly even when u_max is not a multiple of u_step.
function sweep_grid(u_max::Float64, u_step::Float64)
    us = collect(-u_max:u_step:u_max)
    push!(us, 0.0)
    return sort(unique(round.(us, digits = 6)))
end

# The study's design, rebuilt with the pipeline's own Config constructor.
function scenario_cfg(tp, m, ess2, N_init; seed, u_max)
    return _build_cfg(Float64(m), Float64(N_init), Float64(tp),
                      Float64(u_max), Int(ess2);
                      ess_1           = ESS1,
                      Tsize           = TSIZE,
                      run_in          = RUN_IN,
                      true_sigma      = TRUE_SIGMA,
                      alpha_target    = ALPHA_LEVEL,
                      true_gap        = TRUE_GAP,
                      lipschitz_delta = 0.025,     # unused by this sweep
                      seed            = Int(seed))
end

function compute_scengrid(tp, m, ess2, N_init;
                          seed, u_max, u_step, num_trials, crit_trials)
    cfg   = scenario_cfg(tp, m, ess2, N_init; seed = seed, u_max = u_max)
    sigma = cfg.true_sigma

    # Step 1, the study's own calibration: (1-alpha) quantile of the H0
    # statistic at the assumed centre c = 0 (no bootstrap MCSE needed).
    crit_ref, _ = q_of_c(cfg, 0.0; n_trials = crit_trials,
                         seed_offset = SB_CRIT * SEED_SPACING, n_boot = 0)

    # Step 2, realized alpha at that fixed threshold along the grid. Every
    # point gets its own fresh seed band, and none of them is the calibration
    # band, so alpha_hat at u = 0 is an independent re-measurement of the
    # nominal level rather than the calibration sample read back.
    us        = sweep_grid(u_max, u_step)
    alpha_hat = Vector{Float64}(undef, length(us))
    for (i, u) in enumerate(us)
        alpha_hat[i] = alpha_of_c(cfg, u * sigma, crit_ref;
                                  n_trials    = num_trials,
                                  seed_offset = (SB_SWEEP + i) * SEED_SPACING)
    end

    is_calib = [isapprox(u, 0.0; atol = 1e-9) ? 1 : 0 for u in us]

    return (us = us, alpha_hat = alpha_hat, is_calib = is_calib,
            sigma = sigma, crit_ref = crit_ref, cfg = cfg)
end

# ---- Main --------------------------------------------------------------------

function main()
    tp          = length(ARGS) >= 1 ? parse(Float64, ARGS[1])  : TP_CELL
    m           = length(ARGS) >= 2 ? parse(Float64, ARGS[2])  : M_CELL
    ess2        = length(ARGS) >= 3 ? parse(Int, ARGS[3])      : ESS2_CELL
    N_init      = length(ARGS) >= 4 ? parse(Int, ARGS[4])      : NINIT_CELL
    outpath     = length(ARGS) >= 5 ? ARGS[5]                  : OUT_PATH
    seed        = length(ARGS) >= 6 ? parse(Int, ARGS[6])      : SWEEP_SEED
    u_max       = length(ARGS) >= 7 ? parse(Float64, ARGS[7])  : U_MAX
    u_step      = length(ARGS) >= 8 ? parse(Float64, ARGS[8])  : U_STEP
    num_trials  = length(ARGS) >= 9 ? parse(Int, ARGS[9])      : NUM_TRIALS
    crit_trials = length(ARGS) >= 10 ? parse(Int, ARGS[10])    : CRIT_TRIALS

    0 < num_trials <= SEED_SPACING ||
        error("num_trials must lie in 1:$(SEED_SPACING) (seed discipline)")
    0 < crit_trials <= SEED_SPACING ||
        error("crit_trials must lie in 1:$(SEED_SPACING) (seed discipline)")
    u_max > 0 && u_step > 0 || error("u_max and u_step must be positive")

    res = compute_scengrid(tp, m, ess2, N_init; seed = seed, u_max = u_max,
                           u_step = u_step, num_trials = num_trials,
                           crit_trials = crit_trials)
    cfg = res.cfg

    mkpath(dirname(outpath))
    # Plain CSV (no CSV.jl/DataFrames -> no extra load cost, as in render_apstat.jl).
    open(outpath, "w") do io
        println(io, "u,c,alpha_hat,num_trials,is_calib,crit_ref,crit_trials,",
                    "alpha_target,tp,m,prior_ess_2,N_init,true_sigma,Tsize,run_in")
        @inbounds for i in eachindex(res.us)
            println(io, res.us[i], ",", res.us[i] * res.sigma, ",", res.alpha_hat[i], ",",
                        num_trials, ",", res.is_calib[i], ",", res.crit_ref, ",",
                        crit_trials, ",", cfg.alpha_level, ",", cfg.tp, ",",
                        cfg.mu_prior, ",", cfg.ess_2, ",", cfg.N_init, ",",
                        cfg.true_sigma, ",", cfg.Tsize, ",", cfg.run_in)
        end
    end
    println(outpath)   # last line = path, read by R
end

main()
