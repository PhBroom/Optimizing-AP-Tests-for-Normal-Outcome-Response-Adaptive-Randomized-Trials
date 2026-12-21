#
# benchmark_gl_vs_ws.jl
#
# Comparison of Gauss-Legendre (n = 4, 16, 32) and Welch-Satterthwaite for the
# allocation probability P(mu1 > mu2) with unknown variances.
#
# Measures accuracy, speed, and the end-to-end effect on trial paths.
#
# Usage:
#   cd code/supplementary/ws_approximation_benchmarks
#   julia experiments/benchmark_gl_vs_ws.jl
#

using Random
using Statistics
using StatsBase
using Distributions
using QuadGK
using FastGaussQuadrature
using BenchmarkTools
using Printf
using DataFrames
using CSV

include(joinpath(@__DIR__, "..", "functions", "functions_unkv_new.jl"))
include(joinpath(@__DIR__, "..", "functions", "functions_saa_vs_quadrature.jl"))

# ============================================================================
# Experiment-specific analysis functions
# ============================================================================

function run_accuracy_check(cases)
    methods = String[]
    max_err = Float64[]
    rms_err = Float64[]

    refs = [pgreater_NIX_quadgk_ref(p1, p2) for (_, p1, p2) in cases]

    for n in (4, 16, 32)
        vals = [pgreater_NIX_gl(p1, p2; n = n) for (_, p1, p2) in cases]
        push!(methods, "GL n=$n")
        push!(max_err, maximum(abs.(vals .- refs)))
        push!(rms_err, sqrt(mean((vals .- refs) .^ 2)))
    end

    ws_vals = [pgreater_NIX_ws(p1, p2) for (_, p1, p2) in cases]
    push!(methods, "Welch-Satterthwaite")
    push!(max_err, maximum(abs.(ws_vals .- refs)))
    push!(rms_err, sqrt(mean((ws_vals .- refs) .^ 2)))

    return DataFrame(method = methods, max_abs_error = max_err, rms_error = rms_err)
end

function run_micro_benchmark(par1, par2)
    rows = NamedTuple[]

    for n in (4, 16, 32)
        b = @benchmark pgreater_NIX_gl($par1, $par2; n = $n)
        push!(rows, (
            method = "GL n=$n",
            median_ns = median(b.times),
            allocs = b.allocs,
            mem = b.memory
        ))
    end

    b = @benchmark pgreater_NIX_ws($par1, $par2)
    push!(rows, (
        method = "Welch-Satterthwaite",
        median_ns = median(b.times),
        allocs = b.allocs,
        mem = b.memory
    ))

    return DataFrame(rows)
end

# ============================================================================
# Main program
# ============================================================================

println("=" ^ 78)
println("Benchmark: Gauss-Legendre (n=4,16,32) vs. Welch-Satterthwaite")
println("=" ^ 78)

println("\n[1/3] Accuracy over a realistic posterior grid (50 cases)")
println("-" ^ 78)
cases = build_test_posteriors(seed = 42)
acc_df = run_accuracy_check(cases)
show(stdout, MIME"text/plain"(), acc_df)
println()

println("\n[2/3] Mikro-Benchmark (typische Posterior-Konfiguration)")
println("-" ^ 78)

par_1_demo = convert_gamma_to_chisq((V = 2.0, a = 0.5, m = -1.8, b = 0.81 * 0.5))
par_2_demo = convert_gamma_to_chisq((V = 2.0, a = 0.5, m = -1.8, b = 0.81 * 0.5))
@printf("Demo-Parameter: par1=%s\n             par2=%s\n", par_1_demo, par_2_demo)
ref_demo = pgreater_NIX_quadgk_ref(par_1_demo, par_2_demo)
@printf("Referenzwert P(mu1>mu2) = %.10f\n\n", ref_demo)

bench_df = run_micro_benchmark(par_1_demo, par_2_demo)
bench_df.median_us = bench_df.median_ns ./ 1_000
show(stdout, MIME"text/plain"(), bench_df)
println()

println("\n[3/3] End-to-end trial loop (1 scenario, 100 trials, serial)")
println("-" ^ 78)

true_mu_1 = -0.5
true_mu_0 =  0.0
true_sigma = 0.9
Tsize = 140
N_init = 4
tp = 1.0
tpp = 0
n_1 = 2; n_2 = 2; m = 0.0
gpar = (V = float(n_1), a = (n_1 - 1) / 2, m = m, b = 0.9^2 * (n_1 - 1) / 2)
par_1_e2e = gpar
par_2_e2e = gpar
n_trials = 100
master_seed = 42

backends = [
    ("GL n=4",             (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 4)),
    ("GL n=16",            (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 16)),
    ("GL n=32",            (p1, p2) -> pgreater_NIX_gl(p1, p2; n = 32)),
    ("Welch-Satterthwaite",(p1, p2) -> pgreater_NIX_ws(p1, p2)),
]

for (_, fn) in backends
    run_serial_scenario(fn; n_trials = 2, master_seed = master_seed,
        Tsize = Tsize, true_mu_1 = true_mu_1, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1_e2e, par_2 = par_2_e2e, N_init = N_init, tp = tp,
        tpp = tpp, decreasing = true)
end

results = Dict{String, Any}()
for (label, fn) in backends
    res = run_serial_scenario(fn; n_trials = n_trials, master_seed = master_seed,
        Tsize = Tsize, true_mu_1 = true_mu_1, true_mu_2 = true_mu_0, true_sigma = true_sigma,
        par_1 = par_1_e2e, par_2 = par_2_e2e, N_init = N_init, tp = tp,
        tpp = tpp, decreasing = true)
    results[label] = res
    @printf("  %-20s  total=%7.3fs  per_trial=%7.4fs  mean_final_N1=%5.2f\n",
            label, res.elapsed, res.elapsed / n_trials, mean(res.final_N1))
end

println("\nMAE of allocation_prob paths vs. GL n=4 (mean trial MAE):")
ref_paths = results["GL n=4"].paths
e2e_rows = NamedTuple[]
for (label, _) in backends
    paths = results[label].paths
    mae = mean([mean(abs.(paths[k] .- ref_paths[k])) for k in 1:n_trials])
    pn1_diff = mean(abs.(results[label].final_N1 .- results["GL n=4"].final_N1))
    @printf("  %-20s  MAE_path=%.6f   |ΔN1|=%.2f\n", label, mae, pn1_diff)
    push!(e2e_rows, (
        backend = label,
        total_seconds = results[label].elapsed,
        seconds_per_trial = results[label].elapsed / n_trials,
        mean_final_N1 = mean(results[label].final_N1),
        mae_path_vs_GL4 = mae,
        mean_abs_dN1_vs_GL4 = pn1_diff,
    ))
end

out_dir = joinpath(@__DIR__, "..", "results", "generated")
mkpath(out_dir)
acc_path   = joinpath(out_dir, "results_gl_vs_ws_accuracy.csv")
bench_path = joinpath(out_dir, "results_gl_vs_ws_microbench.csv")
e2e_path   = joinpath(out_dir, "results_gl_vs_ws_e2e.csv")

CSV.write(acc_path, acc_df)
CSV.write(bench_path, bench_df)
CSV.write(e2e_path, DataFrame(e2e_rows))

println("\nGeschrieben:")
println("  ", acc_path)
println("  ", bench_path)
println("  ", e2e_path)
println("\nDone.")
