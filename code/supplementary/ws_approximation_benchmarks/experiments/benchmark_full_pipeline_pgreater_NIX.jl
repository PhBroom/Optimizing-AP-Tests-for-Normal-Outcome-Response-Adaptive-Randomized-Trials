#
# benchmark_full_pipeline_pgreater_NIX.jl
#
# End-to-end comparison: the full pipeline
# `run_multiple_trials_all_tests_dist_faster` (functions_unkv_dist.jl) is run
# with different implementations of the integral `pgreater_NIX`:
#   - quadgk as in functions_unkv_dist.jl (rtol=1e-4, ±3 sd)
#   - quadgk high-precision reference (rtol=1e-12)
#   - Gauss-Legendre n=4/16/64 (as in functions_unkv_new.jl)
#   - SAA Rao-Blackwell  N=100/500/1000
#   - SAA direct         N=5000
#
# Usage:
#   cd code/supplementary/ws_approximation_benchmarks
#   julia experiments/benchmark_full_pipeline_pgreater_NIX.jl
#

using Random
using Statistics
using StatsBase
using Distributions
using QuadGK
using FastGaussQuadrature
using Printf
using DataFrames
using HypothesisTests
using CSV

include(joinpath(@__DIR__, "..", "functions", "functions_unkv_dist.jl"))
include(joinpath(@__DIR__, "..", "functions", "functions_saa_vs_quadrature.jl"))

# ============================================================================
# Main program
# ============================================================================

println("=" ^ 78)
println("Full-pipeline benchmark: comparison of pgreater_NIX backends")
println("=" ^ 78)

const TRUE_MU_1   = -0.5
const TRUE_MU_0   =  0.0
const TRUE_SIGMA  =  0.9
const TSIZE       = 140
const N_INIT      = 4
const TP          = 1.0
const ALPHA_LEVEL = 0.025
const RUN_IN      = 140
const TPP         = 0
const DECREASING  = true

let n_1 = 2, n_2 = 2, m = 0.0, true_var = 0.9^2
    global PAR_1, PAR_2
    p1 = nig_posterior_match(n_1, 0.0, true_var)
    p2 = nig_posterior_match(n_2, 0.0, true_var)
    PAR_1 = (V = p1.V, a = p1.a, m = m, b = p1.b)
    PAR_2 = (V = p2.V, a = p2.a, m = m, b = p2.b)
end

const N_TRIALS         = 200
const N_RANDOMIZATIONS = 1000
const SEED             = 42

println(@sprintf("\nScenario: Tsize=%d, N_init=%d, n_1=n_2=2, m=0, mu1=%.2f, mu0=%.2f, sigma=%.2f",
                 TSIZE, N_INIT, TRUE_MU_1, TRUE_MU_0, TRUE_SIGMA))
println(@sprintf("Workload: n_trials=%d, n_randomizations=%d, seed=%d  (serial, no pmap)",
                 N_TRIALS, N_RANDOMIZATIONS, SEED))

backends = [
    ("quadgk_orig (current dist)", (p1, p2) -> pgreater_NIX_quadgk_orig(p1, p2)),
    ("quadgk_high (reference)",    (p1, p2) -> pgreater_NIX_quadgk_ref(p1, p2)),
    ("GL n=4 (current new)",       (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 4)),
    ("GL n=16",                    (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 16)),
    ("GL n=64",                    (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 64)),
    ("Welch-Satterthwaite",        (p1, p2) -> pgreater_NIX_ws(p1, p2)),
    ("SAA-RB N=100",               (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 100)[1]),
    ("SAA-RB N=500",               (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 500)[1]),
    ("SAA-RB N=1000",              (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 1000)[1]),
    ("SAA-direct N=5000",          (p1, p2) -> pgreater_NIX_saa_direct(p1, p2; N = 5000)[1]),
]

v2_backend_labels = Set([
    "quadgk_orig (current dist)",
    "GL n=4 (current new)",
    "GL n=16",
    "Welch-Satterthwaite",
])

println("\nWarm-up (Compilation) ...")
for (label, fn) in backends
    run_multiple_trials_all_tests_serial_pf(
        n_trials = 2, n_randomizations = 5, Tsize = TSIZE,
        true_mu_1 = TRUE_MU_1, true_mu_0 = TRUE_MU_0, true_sigma = TRUE_SIGMA,
        par_1 = PAR_1, par_2 = PAR_2, N_init = N_INIT, tp = TP,
        alpha_level = ALPHA_LEVEL, run_in = RUN_IN, tpp = TPP,
        decreasing = DECREASING, seed = SEED, prob_fn = fn,
    )
    if label in v2_backend_labels
        run_multiple_trials_all_tests_serial_pf_v2(
            n_trials = 2, n_randomizations = 5, Tsize = TSIZE,
            true_mu_1 = TRUE_MU_1, true_mu_0 = TRUE_MU_0, true_sigma = TRUE_SIGMA,
            par_1 = PAR_1, par_2 = PAR_2, N_init = N_INIT, tp = TP,
            alpha_level = ALPHA_LEVEL, run_in = RUN_IN, tpp = TPP,
            decreasing = DECREASING, seed = SEED, prob_fn = fn,
        )
    end
end

function _measure(fn, runner)
    elapsed = @elapsed res = runner(
        n_trials = N_TRIALS, n_randomizations = N_RANDOMIZATIONS, Tsize = TSIZE,
        true_mu_1 = TRUE_MU_1, true_mu_0 = TRUE_MU_0, true_sigma = TRUE_SIGMA,
        par_1 = PAR_1, par_2 = PAR_2, N_init = N_INIT, tp = TP,
        alpha_level = ALPHA_LEVEL, run_in = RUN_IN, tpp = TPP,
        decreasing = DECREASING, seed = SEED, prob_fn = fn,
    )
    return elapsed, res
end

function _row_from_result(label, version, elapsed, res)
    return (
        backend = label,
        version = version,
        seconds_total = elapsed,
        seconds_per_trial = elapsed / N_TRIALS,
        ens_H0 = res.ens_H0,
        ens_HA = res.ens_HA,
        pwr_rand_t = res.pwr_rand_t,
        alpha_rand_t = res.alpha_rand_t,
        pwr_rand_U = res.pwr_rand_U,
        alpha_rand_U = res.alpha_rand_U,
        pwr_rand_Z = res.pwr_rand_Z,
        alpha_rand_Z = res.alpha_rand_Z,
        pwr_ttest = res.pwr_ttest,
        alpha_ttest = res.alpha_ttest,
        pwr_allo = res.pwr_allo,
        alpha_allo = res.alpha_allo,
    )
end

println("\nMeasuring ...")
rows = NamedTuple[]
for (label, fn) in backends
    elapsed, res = _measure(fn, run_multiple_trials_all_tests_serial_pf)
    push!(rows, _row_from_result(label, "v1", elapsed, res))
    @printf("  v1  %-28s  %7.3fs  (%.4fs/trial)  pwr_rt=%.3f  pwr_tt=%.3f  pwr_allo=%.3f\n",
            label, elapsed, elapsed / N_TRIALS,
            res.pwr_rand_t, res.pwr_ttest, res.pwr_allo)

    if label in v2_backend_labels
        elapsed2, res2 = _measure(fn, run_multiple_trials_all_tests_serial_pf_v2)
        push!(rows, _row_from_result(label, "v2", elapsed2, res2))
        @printf("  v2  %-28s  %7.3fs  (%.4fs/trial)  pwr_rt=%.3f  pwr_tt=%.3f  pwr_allo=%.3f   speedup=%.2fx vs v1\n",
                label, elapsed2, elapsed2 / N_TRIALS,
                res2.pwr_rand_t, res2.pwr_ttest, res2.pwr_allo, elapsed / elapsed2)
    end
end

df = DataFrame(rows)

ref_seconds = df[(df.backend .== "quadgk_orig (current dist)") .& (df.version .== "v1"),
                 :seconds_total][1]
df.speedup_vs_baseline = ref_seconds ./ df.seconds_total

println("\nFull table:")
show(stdout, MIME"text/plain"(), df)
println()

mkpath(joinpath(@__DIR__, "..", "results", "generated"))
out_path = joinpath(@__DIR__, "..", "results", "generated", "results_full_pipeline_pgreater_NIX.csv")
CSV.write(out_path, df)
println("\nSaved: ", out_path)
println("\nDone.")
