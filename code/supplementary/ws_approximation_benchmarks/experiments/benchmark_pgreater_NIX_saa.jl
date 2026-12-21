#
# benchmark_pgreater_NIX_saa.jl
#
# Accuracy and runtime of the sample-average approximation (SAA) against
# Gauss-Legendre quadrature for the allocation probability P(mu1 > mu2) with
# unknown variances.
#
# Usage:
#   cd code/supplementary/ws_approximation_benchmarks
#   julia experiments/benchmark_pgreater_NIX_saa.jl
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

function run_accuracy_check(cases; N_saa = (50, 100, 500, 1000), seed::Int = 42)
    methods = String[]
    max_err = Float64[]
    rms_err = Float64[]
    mean_se = Float64[]

    refs = [pgreater_NIX_quadgk_ref(p1, p2) for (_, p1, p2) in cases]

    gl_vals = [pgreater_NIX(p1, p2) for (_, p1, p2) in cases]
    push!(methods, "GL n=4 (current)")
    push!(max_err, maximum(abs.(gl_vals .- refs)))
    push!(rms_err, sqrt(mean((gl_vals .- refs) .^ 2)))
    push!(mean_se, NaN)

    ws_vals = [pgreater_NIX_ws(p1, p2) for (_, p1, p2) in cases]
    push!(methods, "Welch-Satterthwaite")
    push!(max_err, maximum(abs.(ws_vals .- refs)))
    push!(rms_err, sqrt(mean((ws_vals .- refs) .^ 2)))
    push!(mean_se, NaN)

    for n in (8, 16, 64)
        vals = [pgreater_NIX(p1, p2; n = n) for (_, p1, p2) in cases]
        push!(methods, "GL n=$n")
        push!(max_err, maximum(abs.(vals .- refs)))
        push!(rms_err, sqrt(mean((vals .- refs) .^ 2)))
        push!(mean_se, NaN)
    end

    for N in N_saa
        rng = MersenneTwister(seed)
        out = [pgreater_NIX_saa_rb(p1, p2; N = N, rng = rng) for (_, p1, p2) in cases]
        vals = [o[1] for o in out]
        ses  = [o[2] for o in out]
        push!(methods, "SAA-RB N=$N")
        push!(max_err, maximum(abs.(vals .- refs)))
        push!(rms_err, sqrt(mean((vals .- refs) .^ 2)))
        push!(mean_se, mean(ses))
    end

    for N in (500, 5000)
        rng = MersenneTwister(seed)
        out = [pgreater_NIX_saa_direct(p1, p2; N = N, rng = rng) for (_, p1, p2) in cases]
        vals = [o[1] for o in out]
        ses  = [o[2] for o in out]
        push!(methods, "SAA-dir N=$N")
        push!(max_err, maximum(abs.(vals .- refs)))
        push!(rms_err, sqrt(mean((vals .- refs) .^ 2)))
        push!(mean_se, mean(ses))
    end

    return DataFrame(method = methods, max_abs_error = max_err, rms_error = rms_err, mean_mc_se = mean_se)
end

function run_micro_benchmark(par1, par2)
    rows = NamedTuple[]

    for n in (4, 8, 16, 64)
        b = @benchmark pgreater_NIX($par1, $par2; n = $n)
        push!(rows, (method = "GL n=$n", median_ns = median(b.times), allocs = b.allocs, mem = b.memory))
    end

    b = @benchmark pgreater_NIX_ws($par1, $par2)
    push!(rows, (method = "Welch-Satterthwaite", median_ns = median(b.times), allocs = b.allocs, mem = b.memory))

    for N in (50, 100, 500, 1000)
        rng = MersenneTwister(42)
        b = @benchmark pgreater_NIX_saa_rb($par1, $par2; N = $N, rng = $rng)
        push!(rows, (method = "SAA-RB N=$N", median_ns = median(b.times), allocs = b.allocs, mem = b.memory))
    end

    for N in (500, 5000)
        rng = MersenneTwister(42)
        b = @benchmark pgreater_NIX_saa_direct($par1, $par2; N = $N, rng = $rng)
        push!(rows, (method = "SAA-dir N=$N", median_ns = median(b.times), allocs = b.allocs, mem = b.memory))
    end

    b = @benchmark pgreater_NIX_quadgk_ref($par1, $par2)
    push!(rows, (method = "quadgk ref", median_ns = median(b.times), allocs = b.allocs, mem = b.memory))

    return DataFrame(rows)
end

# ============================================================================
# Main program
# ============================================================================

println("=" ^ 78)
println("Benchmark: sample-average approximation vs. Gauss-Legendre for pgreater_NIX")
println("=" ^ 78)

println("\n[1/3] Correctness check over a realistic posterior grid")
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

println("\n[3/3] End-to-end trial loop (1 scenario, 50 trials, serial)")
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
n_trials = 50
master_seed = 42

backends = [
    ("GL n=4 (current)",   (p1, p2) -> pgreater_NIX(p1, p2; n = 4)),
    ("Welch-Satterthwaite",(p1, p2) -> pgreater_NIX_ws(p1, p2)),
    ("SAA-RB N=100",       (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 100,  rng = Random.default_rng())[1]),
    ("SAA-RB N=500",       (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 500,  rng = Random.default_rng())[1]),
    ("SAA-RB N=1000",      (p1, p2) -> pgreater_NIX_saa_rb(p1, p2; N = 1000, rng = Random.default_rng())[1]),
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

println("\nMAE of allocation_prob paths vs. GL n=4 (mean trial MAE over 50 trials):")
ref_paths = results["GL n=4 (current)"].paths
e2e_rows = NamedTuple[]
for (label, _) in backends
    paths = results[label].paths
    mae = mean([mean(abs.(paths[k] .- ref_paths[k])) for k in 1:n_trials])
    pn1_diff = mean(abs.(results[label].final_N1 .- results["GL n=4 (current)"].final_N1))
    @printf("  %-20s  MAE_path=%.5f   |dN1|=%.2f\n", label, mae, pn1_diff)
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
acc_path   = joinpath(out_dir, "results_pgreater_NIX_saa_accuracy.csv")
bench_path = joinpath(out_dir, "results_pgreater_NIX_saa_microbench.csv")
e2e_path   = joinpath(out_dir, "results_pgreater_NIX_saa_e2e.csv")

CSV.write(acc_path, acc_df)
CSV.write(bench_path, bench_df)
CSV.write(e2e_path, DataFrame(e2e_rows))

println("\nGeschrieben:")
println("  ", acc_path)
println("  ", bench_path)
println("  ", e2e_path)
println("\nDone.")
