#
# benchmark_gl_vs_ws_by_ess.jl
#
# Benchmark of Gauss-Legendre (n = 4, 16, 32) against Welch-Satterthwaite by
# the prior ESS of each arm (prior alone and posterior after 70 outcomes per
# arm) and three variance regimes (equal, control variance smaller or larger).
# Reference: high-precision adaptive QuadGK (pgreater_NIX_quadgk_ref).
# Supplement: tab:gl-vs-ws and Fig. S1.
#
# Usage:
#   cd code/supplementary/ws_approximation_benchmarks
#   julia experiments/benchmark_gl_vs_ws_by_ess.jl
#

using Random
using Statistics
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
# Experiment-specific analysis function
# ============================================================================

const VARIANCE_REGIMES = [
    (:equal,       1.0,  0.9 ),
    (:ref_smaller, 0.25, 0.45),
    (:ref_larger,  4.0,  1.8 ),
]

function benchmark_for_ess(ess::Int; seed::Int=42)
    true_mu_1 = -0.5
    true_mu_0 = 0.0
    true_sigma_1 = 0.9
    base_sigsq = 0.81

    m_values = [-1.8, -0.9, 0.0, 0.9, 1.8]

    results = NamedTuple[]

    for (regime_name, factor, true_sigma_2) in VARIANCE_REGIMES
        rng = MersenneTwister(seed)
        cases = Vector{Tuple{NamedTuple, NamedTuple}}()

        for m in m_values
            gpar1 = (V = float(ess), a = (ess - 1) / 2, m = m,
                     b = base_sigsq * ((ess - 1) / 2))
            gpar2 = (V = float(ess), a = (ess - 1) / 2, m = m,
                     b = base_sigsq * factor * ((ess - 1) / 2))
            par1 = convert_gamma_to_chisq(gpar1)
            par2 = convert_gamma_to_chisq(gpar2)
            push!(cases, (par1, par2))

            y1 = rand(rng, Normal(true_mu_1, true_sigma_1), 70)
            y2 = rand(rng, Normal(true_mu_0, true_sigma_2), 70)
            upd1 = update_par_nichisq(y1, par1)
            upd2 = update_par_nichisq(y2, par2)
            push!(cases, (upd1, upd2))
        end

        refs = [pgreater_NIX_quadgk_ref(p1, p2) for (p1, p2) in cases]

        par_demo_1 = cases[5][1]
        par_demo_2 = cases[5][2]

        for n in (4, 16, 32)
            vals = [pgreater_NIX_gl(p1, p2; n = n) for (p1, p2) in cases]
            max_err = maximum(abs.(vals .- refs))
            rms_err = sqrt(mean((vals .- refs) .^ 2))

            b = @benchmark pgreater_NIX_gl($par_demo_1, $par_demo_2; n = $n)
            median_time_us = median(b.times) / 1000

            push!(results, (
                ESS = ess,
                Variance_Regime = String(regime_name),
                Method = "GL n=$n",
                Max_Error = max_err,
                RMS_Error = rms_err,
                Time_us = median_time_us,
            ))
        end

        ws_vals = [pgreater_NIX_ws(p1, p2) for (p1, p2) in cases]
        max_err_ws = maximum(abs.(ws_vals .- refs))
        rms_err_ws = sqrt(mean((ws_vals .- refs) .^ 2))

        b_ws = @benchmark pgreater_NIX_ws($par_demo_1, $par_demo_2)
        median_time_ws = median(b_ws.times) / 1000

        push!(results, (
            ESS = ess,
            Variance_Regime = String(regime_name),
            Method = "Welch-Satterthwaite",
            Max_Error = max_err_ws,
            RMS_Error = rms_err_ws,
            Time_us = median_time_ws,
        ))
    end

    return results
end

# ============================================================================
# Main program
# ============================================================================

println("=" ^ 90)
println("Benchmark: GL vs. Welch-Satterthwaite by posterior strength (ESS)")
println("=" ^ 90)

ess_values = collect(2:1:140)

all_results = NamedTuple[]
for ess in ess_values
    println("\nBenchmarke ESS=$ess ...")
    res = benchmark_for_ess(ess)
    append!(all_results, res)
end

df_results = DataFrame(all_results)

# ============================================================================
# Output
# ============================================================================

const ERR_THRESHOLD = 1e-3
const METHOD_ORDER  = ["Welch-Satterthwaite", "GL n=4", "GL n=16", "GL n=32"]
const METHOD_SHORT  = Dict(
    "Welch-Satterthwaite" => "WS",
    "GL n=4"  => "GL4",
    "GL n=16" => "GL16",
    "GL n=32" => "GL32",
)

regime_names = String.(first.(VARIANCE_REGIMES))

function wide_table(df_regime::DataFrame)
    df_err  = unstack(df_regime, :ESS, :Method, :Max_Error; combine = first)
    df_time = unstack(df_regime, :ESS, :Method, :Time_us;   combine = first)
    for (long, sh) in METHOD_SHORT
        rename!(df_err,  long => sh * "_Err")
        rename!(df_time, long => sh * "_us")
    end
    df_combined = innerjoin(df_err, df_time, on = :ESS)
    cols = Symbol[:ESS]
    for m in METHOD_ORDER
        sh = METHOD_SHORT[m]
        push!(cols, Symbol(sh * "_Err"))
        push!(cols, Symbol(sh * "_us"))
    end
    return sort!(select(df_combined, cols), :ESS)
end

function ws_summary(df_wide::DataFrame, regime::String)
    return DataFrame(
        ESS              = df_wide.ESS,
        Regime           = regime,
        WS_Err           = df_wide.WS_Err,
        WS_us            = df_wide.WS_us,
        ΔErr_vs_GL32     = df_wide.WS_Err .- df_wide.GL32_Err,
        Speedup_vs_GL32  = df_wide.GL32_us ./ df_wide.WS_us,
        WS_under_thr     = df_wide.WS_Err .< ERR_THRESHOLD,
    )
end








for regime in regime_names
    df_regime = filter(:Variance_Regime => ==(regime), df_results)
    df_wide   = wide_table(df_regime)
    df_sum    = ws_summary(df_wide, regime)

    println("\n" * "=" ^ 110)
    println("WIDE: max error and time by method  |  Regime: $regime")
    println("=" ^ 110)
    show(stdout, MIME"text/plain"(), df_wide; allcols = true)
    println()

    println("\n" * "=" ^ 110)
    println("Core WS metrics (comparison vs. GL n=32, threshold $ERR_THRESHOLD)  |  Regime: $regime")
    println("=" ^ 110)
    show(stdout, MIME"text/plain"(), df_sum; allcols = true)
    println()

    n_under = count(df_sum.WS_under_thr)
    n_total = nrow(df_sum)
    median_speedup = round(median(df_sum.Speedup_vs_GL32); digits = 2)
    @printf("  → WS max error < %.0e for %d / %d ESS values | Median speedup vs. GL n=32: %.2fx\n",
            ERR_THRESHOLD, n_under, n_total, median_speedup)
end

mkpath(joinpath(@__DIR__, "..", "results", "generated"))
out_path = joinpath(@__DIR__, "..", "results", "generated", "results_gl_vs_ws_by_ess.csv")
CSV.write(out_path, df_results)
println("\nSaved: $out_path")
println("Plot: run testing/saa_vs_quadrature/experiments/plot_gl_vs_ws_by_ess.R.")

println("\nDone.")
