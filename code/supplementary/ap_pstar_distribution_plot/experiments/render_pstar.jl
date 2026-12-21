ENV["JULIA_NUM_WORKERS"] = get(ENV, "JULIA_NUM_WORKERS", "8")

include(joinpath(@__DIR__, "..", "functions", "explore_scenarios_backend.jl"))

using CSV
using DataFrames
using Printf

const PUBLICATION_ROOT = abspath(joinpath(@__DIR__, "..", "..", ".."))
const AP_CSV = joinpath(
    PUBLICATION_ROOT,
    "Optimization",
    "results",
    "delivered",
    "method_comparison_ap.csv",
)

# Settings for direct or line-by-line execution in Julia or VS Code.
# The optional CLI mode overrides them only when launched by the R driver.
K          = 0.1
ESS2       = 2
SEED       = 1
NUM_TRIALS = 50000
OUT_CSV    = joinpath(
    @__DIR__,
    "..",
    "results",
    "generated",
    @sprintf("ap_pstar_k%.1f_ess%d_nt%d_seed%d.csv", K, ESS2, NUM_TRIALS, SEED),
)

function design_row(df::DataFrame, k::Real, ess2::Integer)
    rows = df[(abs.(df.k .- k) .< 1e-9) .& (df.prior_ess_2 .== ess2), :]
    nrow(rows) == 1 ||
        error("Design (k=$k, ESS₀=$ess2) is not unique: $(nrow(rows)) matches")
    return rows[1, :]
end

function scenario_label(center::Real, k::Real, sigma::Real)
    if isapprox(center, 0.0; atol = 1e-12)
        return "Center 0 (assumed)"
    end
    sign = center < 0 ? "−" : "+"
    return @sprintf("Center %.3f (%skσ)", center, sign)
end

# Optional CLI mode. With no arguments, the settings above are used.
if isempty(ARGS)
    k          = K
    ess2       = ESS2
    outpath    = OUT_CSV
    seed       = SEED
    num_trials = NUM_TRIALS
else
    length(ARGS) >= 3 ||
        error("CLI usage: julia render_pstar.jl <k> <ess2> <out.csv> [seed] [num_trials]")
    k          = parse(Float64, ARGS[1])
    ess2       = parse(Int, ARGS[2])
    outpath    = ARGS[3]
    seed       = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : SEED
    num_trials = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : NUM_TRIALS
end

df = CSV.read(AP_CSV, DataFrame)
row = design_row(df, k, ess2)
Tsize = Int(row.Tsize)
sigma = Float64(row.true_sigma)
params = [
    Float64(row.best_mu_prior_tuned),
    Float64(row.best_N_init),
    Float64(row.best_tp),
]

sim = get_ap_pstar_samples(
    params;
    seed = seed,
    ks = [k],
    prior_ess_1 = Int(row.prior_ess_1),
    prior_ess_2 = Int(row.prior_ess_2),
    treatment_prior_shift = Float64(row.treatment_prior_shift),
    Tsize = Tsize,
    run_in = Int(row.run_in),
    num_trials = num_trials,
)

reference_p_star = if :final_p_star in propertynames(row)
    Float64(row.final_p_star)
elseif :final_avg_ens in propertynames(row)
    Float64(row.final_avg_ens) / Tsize
else
    error("Neither final_p_star nor final_avg_ens is available in the AP CSV.")
end

output = DataFrame(
    scenario = String[],
    scenario_center = Float64[],
    p_star = Float64[],
    reference_p_star = Float64[],
    Tsize = Int[],
    num_trials = Int[],
)

for (i, center) in enumerate(sim.centers)
    label = scenario_label(center, k, sigma)
    for n1 in sim.ha_n1[i]
        push!(output, (
            label,
            Float64(center),
            Float64(n1) / Tsize,
            reference_p_star,
            Tsize,
            num_trials,
        ))
    end
end

mkpath(dirname(outpath))
CSV.write(outpath, output)
println(outpath)
