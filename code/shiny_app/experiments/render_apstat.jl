################################################################################
# render_apstat.jl: H0 and H1 samples of the AP test statistic for one scenario
#
# Called by ur_design_proposal/app.R when a scenario of the broad simulation
# study (tabs "tp,m,n" and "Burn-in") is clicked and "Compute" is pressed. Uses
# the backend of "AP: H0 vs HA" (get_null_distribution_ap) with a single
# scenario centre (ks = []), so exactly one H0 and one H1 distribution.
# num_trials sets the number of simulations.
#
# Runs serially (JULIA_NUM_WORKERS = 0): starting workers (~6 s) costs more than
# parallelism saves for one run. Plots.jl is not loaded (~4 s), the raw samples
# go to a CSV and R draws the histogram.
#
# Mapping from study cell to AP backend (as in simulate_prior_differences_unkv_*):
#   params  = [m, N_init, tp]            (m_{0,i} = m in both arms, c = tp)
#   prior_ess_1 = 2 (treatment arm),  prior_ess_2 = ESS_0 (= n, control arm)
#   H0: no effect (mu1 = mu2 = 0),  H1: treatment effect (mu1 = -0.5, mu2 = 0)
#   Tsize = 140, run_in = 140, sigma = 0.9 (fixed as in the study)
#
# Usage:
#   julia render_apstat.jl <tp> <m> <ess2> <N_init> <num_trials> <seed> <outpath.csv>
#
# Output: CSV with columns h0,ha (num_trials rows each). Exit code 0 = OK, the
#          last stdout line is the path (read by R).
################################################################################

# Serial execution, no workers (faster for a single run). This must precede
# the include, because the backend calls addprocs while loading.
ENV["JULIA_NUM_WORKERS"] = "0"

include(joinpath(@__DIR__, "..", "functions", "explore_scenarios_backend.jl"))

using Statistics

function compute_apstat_h0h1(; tp, m, ess2, N_init, num_trials, seed)
    ap = get_null_distribution_ap(
        [Float64(m), Float64(N_init), Float64(tp)];
        seed = seed,
        ks = Float64[],                      # one centre -> one H0, one H1
        prior_ess_1 = 2, prior_ess_2 = Int(ess2),
        treatment_prior_shift = 0.0,         # prior mean for both arms = m
        crit_method = "max", Tsize = 140, run_in = 140,
        num_trials = num_trials,
    )
    return ap.h0_dists[1], ap.ha_dists[1]
end

function main()
    length(ARGS) >= 7 ||
        error("Usage: julia render_apstat.jl <tp> <m> <ess2> <N_init> <num_trials> <seed> <outpath.csv>")
    tp         = parse(Float64, ARGS[1])
    m          = parse(Float64, ARGS[2])
    ess2       = parse(Int,     ARGS[3])
    N_init     = parse(Int,     ARGS[4])
    num_trials = parse(Int,     ARGS[5])
    seed       = parse(Int,     ARGS[6])
    outpath    = ARGS[7]

    h0, ha = compute_apstat_h0h1(; tp = tp, m = m, ess2 = ess2,
                                 N_init = N_init, num_trials = num_trials, seed = seed)

    mkpath(dirname(outpath))
    # Plain CSV (no CSV.jl or DataFrames, no extra loading time).
    open(outpath, "w") do io
        println(io, "h0,ha")
        @inbounds for i in eachindex(h0, ha)
            println(io, h0[i], ",", ha[i])
        end
    end
    println(outpath)   # last line = path, read by R
end

main()
