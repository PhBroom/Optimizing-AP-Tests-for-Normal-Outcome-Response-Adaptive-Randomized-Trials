################################################################################
# render_certcell.jl: per-cell distribution plots of an AP design from the
#                        certification grid, at either of its two thresholds
#
# Draws the AP plots "h0", "h0ha" and "ens" (three scenario centres [0, ±kσ],
# one histogram style, LaTeX labels), with everything
# taken from ONE results file,
#   Optimization/results/delivered/method_comparison_ap.csv,
# which carries BOTH critical values for the same optimised design:
#
#   crit_rule = "3pt"   q_3pt  = crit_discrete_diagnostic, the maximum of the H0
#                       quantiles over the three discrete centres [0, ±kσ],
#                       calibrated only at those three points.
#   crit_rule = "cert"  q_cert = crit_cert, the Lipschitz-certified threshold,
#                       certified over the whole interval |c| ≤ kσ.
#
# Switching crit_rule changes only the threshold, never the design, so the
# comparison is like for like.
#
# "ens" carries no threshold at all: allocation does not depend on it (see
# plot_cert_ens), so crit_rule is ignored there and the reference line is
# final_avg_ens / Tsize.
#
# WHY THIS IS WORTH LOOKING AT
#   The statistic is plotted on its log-odds scale, which is unbounded. In the
#   original run on the probability scale, 36 of the 90 cells had both
#   thresholds above 0.999, the statistic running into its upper bound of 1.
#   On the log-odds scale the H0 histograms no longer pile up at an edge.
#
# BACKEND IDENTITY
#   Includes Optimization/functions/certification.jl (-> worst_case_backend.jl
#   -> misspec_sim.jl) and functions/cert_cells.jl. The AP statistic and the
#   Config are therefore the same ones that produced crit_cert. H0 samples come
#   from collect_T(cfg, c), HA samples from _run_ap(cfg, c - true_gap, c).
#   Arm 1 is the better arm, as everywhere else in the pipeline.
#
# SEED DISCIPLINE (assumption V3)
#   Own seed_base block via SEED, with disjoint bands for H0 and HA per centre.
#   cert_cells.jl refuses a SEED equal to the cell's certificate_seed. The
#   rendered sample is an independent re-measurement, not a replay.
#
# LABELLING: English, LaTeX via LaTeXStrings + GR.
#   GR restrictions apply: no \text{} (use \!-\! for hyphens) and no multi-line
#   LaTeX titles.
#
# RUN (standalone, no arguments -> uses the constants below)
#   julia code/shiny_app/experiments/render_certcell.jl        # from the repo root
#
# RUN (as called by the Shiny app, every argument optional, left to right)
#   julia render_certcell.jl <kind> <k> <ess2> <outpath.png> [seed] [num_trials] [crit_rule]
#     kind      : "h0" | "h0ha" | "ens"
#     crit_rule : "cert" | "3pt"   (ignored for kind = "ens")
#
# Exit code 0 = ok, the last stdout line is the output path.
################################################################################

# ---- Parameters (CLI arguments override these, see main() below) -------------

const KIND       = "h0"       # "h0" | "h0ha" | "ens"
const CRIT_RULE  = "cert"     # "cert" (crit_cert) | "3pt" (crit_discrete_diagnostic)
const K_CELL     = 0.4        # robustness radius of the cell (column `k`)
const ESS2_CELL  = 6          # control-arm prior ESS (column `prior_ess_2`)
const SEED       = 1          # must differ from the cell's certificate_seed
const NUM_TRIALS = 50_000     # replications per centre and hypothesis
const OUT_PATH   = joinpath(@__DIR__, "..", "results", "figures",
                            "ap_certcell_default.png")

# Seed bands inside this script's own seed_base block, disjoint from each other
# and far below CERT_SEED_STRIDE / SEED_SPACING = 40_000.
const SB_CELL_H0 = 1_100
const SB_CELL_HA = 1_200

ENV["JULIA_NUM_WORKERS"] = get(ENV, "JULIA_NUM_WORKERS", "8")

include(joinpath(@__DIR__, "..", "..", "Optimization", "functions",
                 "certification.jl"))

using Plots
using Plots.PlotMeasures        # mm, for larger plot margins
using LaTeXStrings
using DataFrames, CSV
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "functions", "cert_cells.jl"))

gr()
# Margins / font sizes are shared by both PNG families, so they look
# identical side by side at 900 px width.
default(left_margin = 10mm, bottom_margin = 6mm, top_margin = 8mm, right_margin = 5mm,
        titlefontsize = 10, legendfontsize = 7)

# ---- LaTeX building blocks --------------------------------------------------

center_body(c) = isapprox(c, 0.0; atol = 1e-9) ? "\\mathrm{Center}\\ 0\\ \\mathrm{(assumed)}" :
                 (c < 0 ? "\\mathrm{Center}\\ " * @sprintf("%.3f", c) * "\\ (-k\\sigma)" :
                          "\\mathrm{Center}\\ " * @sprintf("%.3f", c) * "\\ (+k\\sigma)")

# ---- Threshold selection -----------------------------------------------------

# Both critical values live in the same CSV row, for the same design. Returns
# the value plus the LaTeX symbol used in the legend.
function crit_of(r, crit_rule::AbstractString)
    if crit_rule == "cert"
        return Float64(r.crit_cert), "q_{\\mathrm{cert}}"
    elseif crit_rule == "3pt"
        return Float64(r.crit_discrete_diagnostic), "q_{3\\mathrm{pt}}"
    else
        error("unknown crit_rule=$crit_rule (expected \"cert\" or \"3pt\")")
    end
end

# ---- Samples -----------------------------------------------------------------

# Per-centre H0 and/or HA samples of the AP statistic, plus the per-centre
# (1-alpha) H0 quantiles and the per-trial allocation counts n1 under HA. Fresh,
# disjoint seeds per centre. The flags keep each plot from paying for samples it
# does not draw (the p* plot needs HA only, the H0 plot needs H0 only).
function cell_samples(cfg; num_trials, with_h0::Bool = true, with_ha::Bool = false)
    centers  = cert_centers(cfg)
    n        = length(centers)
    h0_dists = Vector{Vector{Float64}}(undef, n)
    ha_dists = Vector{Vector{Float64}}(undef, n)
    ha_n1    = Vector{Vector{Int}}(undef, n)
    for (i, c) in enumerate(centers)
        if with_h0
            h0_dists[i] = collect_T(cfg, c; n_trials = num_trials,
                                    seed_offset = (SB_CELL_H0 + i) * SEED_SPACING)
        end
        if with_ha
            T, N1 = _run_ap(cfg, c - cfg.true_gap, c; n_trials = num_trials,
                            seed_offset = (SB_CELL_HA + i) * SEED_SPACING)
            ha_dists[i] = T
            ha_n1[i]    = N1
        end
    end
    crits = with_h0 ? [quantile(h0_dists[i], 1 - cfg.alpha_level) for i in 1:n] : nothing
    return (centers = centers,
            h0_dists = with_h0 ? h0_dists : nothing,
            ha_dists = with_ha ? ha_dists : nothing,
            ha_n1    = with_ha ? ha_n1 : nothing,
            crits    = crits)
end

# ---- Plots (plot_ap_h0 / plot_ap_h0ha structure) ----------------------------

function plot_cert_h0(cfg, r, k, ess2; num_trials, crit_rule)
    s = cell_samples(cfg; num_trials = num_trials, with_h0 = true, with_ha = false)
    q, q_sym = crit_of(r, crit_rule)
    plt = plot(title = latexstring("\\mathrm{AP\\ test}\\quad k=", @sprintf("%.1f", k),
                                   "\\quad \\mathrm{ESS}_0=", ess2,
                                   "\\quad H_0\\ \\mathrm{distributions\\ per\\ scenario}"),
               xlabel = L"\mathrm{logit}(\mathrm{AP}^{\mathrm{next}}_T)",
               ylabel = "Density", legend = :topleft, size = (900, 540))
    for (i, c) in enumerate(s.centers)
        histogram!(plt, s.h0_dists[i]; bins = 60, normalize = :pdf,
                   alpha = 0.40, label = latexstring(center_body(c)))
    end
    vline!(plt, [q]; lw = 3, lc = :black, ls = :solid,
           label = latexstring(q_sym, "=", @sprintf("%.4f", q)))
    for (i, q) in enumerate(s.crits)
        vline!(plt, [q]; lw = 1, lc = :gray, ls = :dash,
               label = i == 1 ? latexstring("\\mathrm{Per}\\!-\\!\\mathrm{scenario}\\ ",
                                            @sprintf("%.3f", 1 - cfg.alpha_level),
                                            "\\ \\mathrm{quantile}") : "")
    end
    return plt
end

function plot_cert_h0ha(cfg, r, k, ess2; num_trials, crit_rule)
    s = cell_samples(cfg; num_trials = num_trials, with_h0 = true, with_ha = true)
    q, q_sym = crit_of(r, crit_rule)
    plt = plot(title = latexstring("\\mathrm{AP\\ test}\\quad k=", @sprintf("%.1f", k),
                                   "\\quad \\mathrm{ESS}_0=", ess2,
                                   "\\quad H_0\\ \\mathrm{(solid)\\ vs}\\ H_1\\ \\mathrm{(filled)}"),
               xlabel = L"\mathrm{logit}(\mathrm{AP}^{\mathrm{next}}_T)", ylabel = "Density",
               legend = :topleft, size = (900, 540))
    for (i, c) in enumerate(s.centers)
        stephist!(plt, s.h0_dists[i]; bins = 60, normalize = :pdf,
                  lw = 2, label = latexstring("H_0\\ ", center_body(c)))
        histogram!(plt, s.ha_dists[i]; bins = 60, normalize = :pdf,
                   alpha = 0.25, label = latexstring("H_1\\ ", center_body(c)))
    end
    vline!(plt, [q]; lw = 3, lc = :black,
           label = latexstring(q_sym, "=", @sprintf("%.4f", q)))
    return plt
end

# Distribution of the realized proportion P*_T = N1/T under H1 (share of
# patients on the better arm).
#
# NOTE: unlike the two plots above this one carries NO critical value, and that
# is not an omission. Allocation is driven by the Thompson sampling alone:
# power_benefit() computes ens = mean(N1) without ever touching `crit` (see
# worst_case_backend.jl), so the distribution of P*_T is bit-identical at q_cert and
# at q_3pt. crit_rule is therefore not a parameter here, and the app offers no
# threshold switch for this plot.
function plot_cert_ens(cfg, r, k, ess2; num_trials)
    s = cell_samples(cfg; num_trials = num_trials, with_h0 = false, with_ha = true)
    Tsize   = cfg.Tsize
    p_star  = Float64(r.final_avg_ens) / Tsize
    # Share of all HA simulations (pooled over the centres) with P*_T < 0.5, i.e.
    # trials in which the better arm ended up with the minority of patients.
    all_n1  = reduce(vcat, s.ha_n1)
    n_tot   = length(all_n1)
    frac_lo = n_tot == 0 ? 0.0 : count(x -> x / Tsize < 0.5, all_n1) / n_tot
    plt = plot(title = latexstring("\\mathrm{AP\\ test\\ (certified)}\\quad k=", @sprintf("%.1f", k),
                                   "\\quad \\mathrm{ESS}_0=", ess2,
                                   "\\quad p^*\\ \\mathrm{distribution}\\ (H_1),\\ \\ P(p^*<0.5)=",
                                   @sprintf("%.1f", 100 * frac_lo), "\\%"),
               xlabel = L"p^* = N_1/T\;\;\mathrm{(share\ of\ patients\ on\ the\ superior\ arm)}",
               ylabel = "Density", legend = :topleft, size = (900, 540))
    # P*_T only takes the values N1/T. Bins of width 2/T with edges between those
    # values hold two of them each. A fixed bin count would leave empty bins.
    # The edges span only the observed range, so the axis keeps its zoom.
    lo, hi = extrema(all_n1)
    edges = collect((lo - 0.5):2:(hi + 1.5)) ./ Tsize
    for (i, c) in enumerate(s.centers)
        histogram!(plt, s.ha_n1[i] ./ Tsize; bins = edges, normalize = :pdf,
                   alpha = 0.40, label = latexstring(center_body(c)))
    end
    vline!(plt, [p_star]; lw = 3, lc = :black, ls = :solid,
           label = latexstring("\\bar{p}^* =",
                               @sprintf("%.3f", p_star)))
    return plt
end

# ---- Main --------------------------------------------------------------------

function main()
    kind       = length(ARGS) >= 1 ? ARGS[1]                 : KIND
    k          = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : K_CELL
    ess2       = length(ARGS) >= 3 ? parse(Int, ARGS[3])     : ESS2_CELL
    outpath    = length(ARGS) >= 4 ? ARGS[4]                 : OUT_PATH
    seed       = length(ARGS) >= 5 ? parse(Int, ARGS[5])     : SEED
    num_trials = length(ARGS) >= 6 ? parse(Int, ARGS[6])     : NUM_TRIALS
    crit_rule  = length(ARGS) >= 7 ? ARGS[7]                 : CRIT_RULE

    0 < num_trials <= SEED_SPACING ||
        error("num_trials must lie in 1:$(SEED_SPACING) (seed discipline)")

    df   = CSV.read(CERT_CSV, DataFrame)
    cell = cert_cell(df, k, ess2; seed = seed)   # guards seed independence (V3)

    plt = if kind == "h0"
        plot_cert_h0(cell.cfg, cell.row, k, ess2; num_trials = num_trials,
                     crit_rule = crit_rule)
    elseif kind == "h0ha"
        plot_cert_h0ha(cell.cfg, cell.row, k, ess2; num_trials = num_trials,
                       crit_rule = crit_rule)
    elseif kind == "ens"
        plot_cert_ens(cell.cfg, cell.row, k, ess2; num_trials = num_trials)
    else
        error("unknown kind=$kind (expected \"h0\", \"h0ha\" or \"ens\")")
    end

    mkpath(dirname(outpath))
    savefig(plt, outpath)
    println(outpath)   # last line = path, read by R
end

main()
