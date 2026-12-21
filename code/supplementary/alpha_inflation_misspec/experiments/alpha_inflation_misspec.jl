################################################################################
# alpha_inflation_misspec.jl
#
# Type I error of the AP test under prior misspecification (main paper,
# tab:type1_misspec). The critical value is calibrated once at u = 0, then both
# true means shift by u*sigma (column k). The fixed critical value no longer
# matches the null distribution. The randomization test (RT) stays calibrated
# because it builds its reference distribution within each trial.
#
# Output: results/generated/alpha_inflation_misspec.csv
#   columns: k, true_mu_shifted, alpha_AP, alpha_randomization_test, power_AP,
#   power_randomization_test, crit_val_AP
################################################################################

include(joinpath(@__DIR__, "../functions/misspec_sim.jl"))

using DataFrames
using CSV
using Statistics
using Printf

################################################################################
# Baseline parameters (as in Optimization/functions/simulate_setup_ap_opt_robust.jl)
################################################################################

const TRUE_MU          = 0.0    # assumed null center
const TRUE_SIGMA       = 0.9
const TSIZE            = 140
const RUN_IN           = 140    # unused by the AP statistic logit(pi^c_{T+1,1})
const N_INIT           = 4
const TP               = 1.0    # c = 1, no tempering
const TPP              = 0
const DECREASING       = true
const ALPHA_LEVEL      = 0.025
const PRIOR_ESS_1      = 2
const PRIOR_ESS_2      = 10
const TREATMENT_SHIFT  = -0.0   # equal prior locations, the arms differ in prior ESS only
const MU_PRIOR_TUNED   = 0.0    # correctly specified at u = 0
const TRUE_GAP         = 0.5    # HA: true_mu_1 = true_mu_shifted - TRUE_GAP (arm 1 better, smaller is better)
const N_TRIALS         = 50_000
const N_RANDS          = 1000    # rerandomizations per RT trial
const SEED_BASE        = 42_000

# Batch size: about 4× the number of workers for good pmap load balancing
const BATCH_SIZE       = max(1, ceil(Int, N_TRIALS / (4 * max(1, nworkers()))))

################################################################################
# Set up prior
################################################################################

p_nig_1 = nig_posterior_match(PRIOR_ESS_1, MU_PRIOR_TUNED + TREATMENT_SHIFT, TRUE_SIGMA^2)
p_nig_2 = nig_posterior_match(PRIOR_ESS_2, MU_PRIOR_TUNED,                   TRUE_SIGMA^2)

# NamedTuples for @everywhere serialization
par_1 = (V = p_nig_1.V, a = p_nig_1.a, m = p_nig_1.m, b = p_nig_1.b)
par_2 = (V = p_nig_2.V, a = p_nig_2.a, m = p_nig_2.m, b = p_nig_2.b)

################################################################################
# helper function: AP statistics for n_trials under a given true mean
################################################################################

function collect_ap_stats(true_mu_1::Float64, true_mu_2::Float64 = true_mu_1; seed_offset::Int = 0)
    seeds   = collect((SEED_BASE + seed_offset + 1):(SEED_BASE + seed_offset + N_TRIALS))
    batches = _make_batches(seeds, BATCH_SIZE)

    all_results = pmap(batches) do batch
        _run_trial_batch_ap(
            batch, TSIZE,
            true_mu_1, true_mu_2, TRUE_SIGMA,
            par_1, par_2,
            TP, N_INIT, RUN_IN, TPP, DECREASING,
        )
    end

    stats = Float64[]
    for (r, _) in all_results
        append!(stats, r)
    end
    return stats
end

################################################################################
# helper function: RT rejections for n_trials under a given true mean
################################################################################

function collect_randomization_test_rejections(true_mu_1::Float64, true_mu_2::Float64; seed_offset::Int = 0)
    seeds   = collect((SEED_BASE + seed_offset + 1):(SEED_BASE + seed_offset + N_TRIALS))
    batches = _make_batches(seeds, BATCH_SIZE)

    all_results = pmap(batches) do batch
        _run_trial_batch_randomization_test(
            batch, TSIZE,
            true_mu_1, true_mu_2, TRUE_SIGMA,
            par_1, par_2,
            TP, N_INIT, N_RANDS, ALPHA_LEVEL, TPP, DECREASING,
        )
    end

    rejects = Int[]
    for (r, _) in all_results
        append!(rejects, r)
    end
    return rejects
end

################################################################################
# Step 1: critical value of the AP test at u = 0 (correctly specified)
################################################################################

println("=" ^ 60)
println("Step 1: AP critical value at k=0 ($(N_TRIALS) trials)")
println("=" ^ 60)

ap_stats_k0 = collect_ap_stats(TRUE_MU; seed_offset = 0)
crit_val_AP = quantile(ap_stats_k0, 1 - ALPHA_LEVEL)

println("  AP statistic median:     $(round(median(ap_stats_k0), digits=4))")
println("  Critical value (k=0):     $(round(crit_val_AP, digits=4))")
println("  Nominal alpha estimate:   $(round(mean(ap_stats_k0 .> crit_val_AP), digits=4))")

################################################################################
# Step 2: grid over u = k ∈ {-1.0, -0.9, ..., 1.0}
################################################################################

k_grid = collect(-1.0:0.1:1.0)

results = NamedTuple{
    (:k, :true_mu_shifted, :alpha_AP, :alpha_randomization_test, :power_AP, :power_randomization_test, :crit_val_AP),
    NTuple{7, Float64}
}[]

println()
println("=" ^ 72)
println("Step 2: grid over k values")
println("  k    | true_mu  | alpha_AP | alpha_randomization_test | power_AP | power_randomization_test")
println("-" ^ 72)

for (i, k) in enumerate(k_grid)
    true_mu_shifted = TRUE_MU + k * TRUE_SIGMA
    true_mu_ha_1    = true_mu_shifted - TRUE_GAP   # HA: arm 1 (treatment) better by TRUE_GAP

    # H0: both arms at the shifted null center
    ap_stats_k   = collect_ap_stats(true_mu_shifted;             seed_offset = i * 100_000)
    randomization_test_rejects_k = collect_randomization_test_rejections(true_mu_shifted, true_mu_shifted;
                                         seed_offset = i * 100_000 + 50_000)

    # HA: arm 1 (treatment) lower by TRUE_GAP, arm 2 (control) at the shifted null
    ap_stats_ha   = collect_ap_stats(true_mu_ha_1, true_mu_shifted;
                                     seed_offset = i * 100_000 + 200_000)
    randomization_test_rejects_ha = collect_randomization_test_rejections(true_mu_ha_1, true_mu_shifted;
                                          seed_offset = i * 100_000 + 250_000)

    alpha_AP = mean(ap_stats_k  .> crit_val_AP)
    alpha_randomization_test = mean(randomization_test_rejects_k)
    power_AP = mean(ap_stats_ha .> crit_val_AP)
    power_randomization_test = mean(randomization_test_rejects_ha)

    push!(results, (
        k               = k,
        true_mu_shifted = true_mu_shifted,
        alpha_AP        = alpha_AP,
        alpha_randomization_test        = alpha_randomization_test,
        power_AP        = power_AP,
        power_randomization_test        = power_randomization_test,
        crit_val_AP     = crit_val_AP,
    ))

    @printf("  %+.1f | %+.4f  | %.4f   | %.4f   | %.4f   | %.4f\n",
            k, true_mu_shifted, alpha_AP, alpha_randomization_test, power_AP, power_randomization_test)
end

################################################################################
# Step 3: export
################################################################################

out_dir  = joinpath(@__DIR__, "../results/generated")
mkpath(out_dir)
out_file = joinpath(out_dir, "alpha_inflation_misspec.csv")

df = DataFrame(results)
CSV.write(out_file, df)

println()
println("=" ^ 60)
println("Result saved: $out_file")
println("Parameter:")
println("  Tsize=$(TSIZE), N_init=$(N_INIT), tp=$(TP), alpha=$(ALPHA_LEVEL)")
println("  prior_ess=($(PRIOR_ESS_1),$(PRIOR_ESS_2)), treatment_shift=$(TREATMENT_SHIFT)")
println("  n_trials=$(N_TRIALS), n_rands=$(N_RANDS), workers=$(nworkers())")
println("=" ^ 60)
