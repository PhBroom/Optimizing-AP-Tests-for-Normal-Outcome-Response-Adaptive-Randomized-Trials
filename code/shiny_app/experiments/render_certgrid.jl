################################################################################
# render_certgrid.jl: alpha(u) sweep of an AP design from the certification
#                        grid, at either of its two critical thresholds
#
# WHAT THIS IS
#   Everything comes from ONE results file,
#     Optimization/results/delivered/method_comparison_ap.csv
#     (produced by Optimization/experiments/hyperopt_grid_ap.py),
#   which carries BOTH critical values for the same optimised design:
#
#     crit_rule = "3pt"   q_3pt  = crit_discrete_diagnostic, the maximum of the
#                         (1-alpha) H0 quantiles over the three discrete centres
#                         [0, -k*sigma, +k*sigma]. It is calibrated only at those
#                         three centres, and the sweep shows that alpha(u) may
#                         exceed alpha between them.
#     crit_rule = "cert"  q_cert = crit_cert, the Lipschitz-certified threshold.
#                         The certificate guarantees sup_{|c| <= k*sigma}
#                         alpha(c) <= CERT at confidence 1 - delta_global. The
#                         sweep is the empirical picture of that guarantee (and
#                         of what happens outside the certified interval).
#
#   Switching crit_rule changes only the threshold, never the design, so the
#   two rules are compared like for like.
#
# BACKEND IDENTITY
#   The script includes Optimization/functions/certification.jl, which in turn
#   includes worst_case_backend.jl / misspec_sim.jl. The AP statistic and the
#   Config construction (_build_cfg, N_init rounded to even) are therefore
#   bit-identical to those used to produce crit_cert. No second AP backend is
#   loaded. alpha(u) is evaluated with alpha_of_c(cfg, c, crit) = mean(T .> crit).
#
# SEED DISCIPLINE (assumption V3 of the certificate)
#   certification.jl sets seed_base = seed * CERT_SEED_STRIDE and reserves all
#   seed bands < 40_000 within one evaluation. This sweep therefore uses its own
#   SWEEP_SEED, which must differ from the cell's `certificate_seed`
#   (3001001..3001090 in the delivered grid). Any SWEEP_SEED in 1..1000 is safe:
#   different seed_base blocks cannot overlap. The sweep is thus an INDEPENDENT
#   re-measurement, not a replay of the certification sample.
#
# UNITS
#   u is the standardised common-null shift in sigma units, the backend works in
#   c = u * sigma. The certified interval is |u| <= k.
#
# RUN (standalone, no arguments -> uses the constants below)
#   julia code/shiny_app/experiments/render_certgrid.jl        # from the repo root
#
# RUN (as called by the Shiny app, every argument optional, left to right)
#   julia render_certgrid.jl <k> <ess2> <outpath.csv> [seed] [u_max] [u_step] [num_trials] [crit_rule]
#     crit_rule : "cert" | "3pt"
#
# OUTPUT: CSV with one row per grid point and the columns
#   u, c, alpha_hat, num_trials, is_boundary, is_cstar, crit_rule, crit_ref,
#   crit_cert, crit_discrete_diagnostic, CERT, alpha_target, k, true_sigma
#   (the per-cell scalars are repeated on every row so R needs to read only one
#   file. crit_ref is the threshold alpha_hat was actually evaluated against,
#   selected by crit_rule. Both candidates are carried alongside it so a cached
#   sweep documents which rule produced it.)
#   Exit code 0 = ok, the last stdout line is the output path.
################################################################################

# ---- Parameters (CLI arguments override these, see main() below) -------------

const K_CELL      = 0.4        # robustness radius of the cell (column `k`)
const ESS2_CELL   = 6          # control-arm prior ESS (column `prior_ess_2`)
const CRIT_RULE   = "cert"     # "cert" (crit_cert) | "3pt" (crit_discrete_diagnostic)
const SWEEP_SEED  = 1          # must differ from the cell's certificate_seed
const U_MAX       = 5.0        # sweep half-width in sigma
const U_STEP      = 0.2        # grid step in sigma
const NUM_TRIALS  = 10_000     # H0 replications per grid point
const OUT_PATH    = joinpath(@__DIR__, "..", "results", "figures",
                             "ap_certgrid_default.csv")

# Seed band for this sweep inside its own seed_base block (see header). Kept
# well below CERT_SEED_STRIDE / SEED_SPACING = 40_000 even for large grids.
const SWEEP_SEED_BLOCK = 1_000

ENV["JULIA_NUM_WORKERS"] = get(ENV, "JULIA_NUM_WORKERS", "8")

const CERT_JL = joinpath(@__DIR__, "..", "..", "Optimization", "functions",
                         "certification.jl")
include(CERT_JL)

using DataFrames, CSV, Statistics

# CERT_CSV, cert_cell(df, k, ess2; seed) and the seed-independence guard.
include(joinpath(@__DIR__, "..", "functions", "cert_cells.jl"))

# ---- Sweep -------------------------------------------------------------------

# Grid in sigma units. The interval boundaries +-k and the certificate's
# worst-case location c_star/sigma are forced into the grid so they are hit
# exactly even when they are not multiples of u_step.
function sweep_grid(k::Float64, sigma::Float64, c_star::Float64,
                    u_max::Float64, u_step::Float64)
    us = collect(-u_max:u_step:u_max)
    append!(us, [0.0, -k, k])
    isfinite(c_star) && push!(us, c_star / sigma)
    return sort(unique(round.(us, digits = 6)))
end

# Both critical values live in the same CSV row, for the same design.
function crit_of(r, crit_rule::AbstractString)
    crit_rule == "cert" && return Float64(r.crit_cert)
    crit_rule == "3pt"  && return Float64(r.crit_discrete_diagnostic)
    error("unknown crit_rule=$crit_rule (expected \"cert\" or \"3pt\")")
end

function compute_certgrid(k, ess2; seed, u_max, u_step, num_trials, crit_rule)
    df   = CSV.read(CERT_CSV, DataFrame)
    cell = cert_cell(df, k, ess2; seed = seed)   # guards seed independence (V3)
    cfg  = cell.cfg
    r    = cell.row

    crit_ref = crit_of(r, crit_rule)
    sigma    = cfg.true_sigma
    c_star   = Float64(r.c_star)
    us       = sweep_grid(Float64(r.k), sigma, c_star, u_max, u_step)

    alpha_hat = Vector{Float64}(undef, length(us))
    for (i, u) in enumerate(us)
        alpha_hat[i] = alpha_of_c(cfg, u * sigma, crit_ref;
                                  n_trials    = num_trials,
                                  seed_offset = (SWEEP_SEED_BLOCK + i) * SEED_SPACING)
    end

    # The grid is rounded to 6 digits (sweep_grid), so the forced points must be
    # matched against their rounded values, not against the raw ones.
    u_star      = round(c_star / sigma, digits = 6)
    is_boundary = [isapprox(abs(u), Float64(r.k); atol = 1e-6) ? 1 : 0 for u in us]
    is_cstar    = [isapprox(u, u_star; atol = 1e-9) ? 1 : 0 for u in us]

    return (us = us, alpha_hat = alpha_hat, is_boundary = is_boundary,
            is_cstar = is_cstar, sigma = sigma, crit_ref = crit_ref, row = r)
end

# ---- Main --------------------------------------------------------------------

function main()
    k          = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : K_CELL
    ess2       = length(ARGS) >= 2 ? parse(Int, ARGS[2])     : ESS2_CELL
    outpath    = length(ARGS) >= 3 ? ARGS[3]                 : OUT_PATH
    seed       = length(ARGS) >= 4 ? parse(Int, ARGS[4])     : SWEEP_SEED
    u_max      = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : U_MAX
    u_step     = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : U_STEP
    num_trials = length(ARGS) >= 7 ? parse(Int, ARGS[7])     : NUM_TRIALS
    crit_rule  = length(ARGS) >= 8 ? ARGS[8]                 : CRIT_RULE

    0 < num_trials <= SEED_SPACING ||
        error("num_trials must lie in 1:$(SEED_SPACING) (seed discipline)")

    res = compute_certgrid(k, ess2; seed = seed, u_max = u_max, u_step = u_step,
                           num_trials = num_trials, crit_rule = crit_rule)
    r = res.row

    mkpath(dirname(outpath))
    open(outpath, "w") do io
        println(io, "u,c,alpha_hat,num_trials,is_boundary,is_cstar,crit_rule,crit_ref,",
                    "crit_cert,crit_discrete_diagnostic,CERT,alpha_target,k,true_sigma")
        @inbounds for i in eachindex(res.us)
            println(io, res.us[i], ",", res.us[i] * res.sigma, ",", res.alpha_hat[i], ",",
                        num_trials, ",", res.is_boundary[i], ",", res.is_cstar[i], ",",
                        crit_rule, ",", res.crit_ref, ",",
                        r.crit_cert, ",", r.crit_discrete_diagnostic, ",", r.CERT, ",",
                        r.alpha_target, ",", r.k, ",", res.sigma)
        end
    end
    println(outpath)   # last line = path, read by R
end

main()
