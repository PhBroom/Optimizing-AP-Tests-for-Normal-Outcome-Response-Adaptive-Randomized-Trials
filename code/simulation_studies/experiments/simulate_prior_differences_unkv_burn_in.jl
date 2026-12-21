using Distributed, CSV, DataFrames, FastGaussQuadrature
# Workers: JULIA_NUM_WORKERS, else SLURM_CPUS_PER_TASK - 1 (one core for this
# coordinating process), else none.
const N_WORKERS = parse(Int, get(ENV, "JULIA_NUM_WORKERS",
                                 string(max(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")) - 1, 0))))
N_WORKERS >= 0 || error("JULIA_NUM_WORKERS must be >= 0, got $N_WORKERS")
N_WORKERS > 0 && addprocs(N_WORKERS; lazy=false)
# Random streams: master seed and study id (see stream_rng in the backend).
const SEED     = 42
const STUDY_ID = 2
const FUNCTIONS_FILE = joinpath(@__DIR__, "..", "functions", "functions_unkv_new_new.jl")
# Budgets per configuration. Production: 50,000 trials, B = 1,000
# re-randomizations, 2,000 bootstrap replicates. SIM_N_TRIALS,
# SIM_N_RANDOMIZATIONS and SIM_N_BOOT override them for smoke runs. The output
# file then gets the suffix _smoke.
const N_TRIALS         = parse(Int, get(ENV, "SIM_N_TRIALS", "50000"))
const N_RANDOMIZATIONS = parse(Int, get(ENV, "SIM_N_RANDOMIZATIONS", "1000"))
const N_BOOT           = parse(Int, get(ENV, "SIM_N_BOOT", "2000"))
const SMOKE   = (N_TRIALS, N_RANDOMIZATIONS, N_BOOT) != (50000, 1000, 2000)
const OUT_CSV = joinpath(@__DIR__, "..", "results", "generated",
                         SMOKE ? "simulation_prior_differences_unkv_burn_in_new_new_smoke.csv" : "simulation_prior_differences_unkv_burn_in_new_new.csv")

@everywhere using DataFrames, Distributions, StatsPlots, StatsBase, Random, HypothesisTests, FastGaussQuadrature

# --- Functions on all workers
@everywhere include($FUNCTIONS_FILE)

# --- Shared parameters (the loop below varies N_init)
@everywhere begin
    Tsize            = 140
    true_mu_1        = -0.5
    true_mu_0        = 0.0
    true_sigma       = 0.9
    N_init           = 4
    tp               = 1.0  # c, fixed in this study
    alpha_level      = 0.025
    run_in           = 140
end


# --- c (tp) is fixed, this study varies N_init
tp = 1.0

# --- Grids: ESS_0 (n), m, N_init
n_values        = [2, 5, 10, 20]
m_values        = -1.8:0.225:1.8
N_init_values   = 4:4:140
tpp_values      = [0]

# --- Progress tracking
total_scenarios = length(n_values) * length(m_values) * length(N_init_values) * length(tpp_values)
completed_ref   = Ref(0)

# --- Results container
results = Vector{Tuple}()
config_id = 0   # position in the fixed grid order, keys the random streams

for n in n_values, m in m_values, N_init in N_init_values, tpp in tpp_values
    global config_id += 1
    t_start = time()

    # match priors like in the first study
    local n_1, true_mu, true_var, p_nig_direct, V01, a01, m01, b01, n_2, V02, a02, m02, b02, par_1, par_2

    n_1      = 2
    true_mu  = 0.0
    true_var = true_sigma^2

    p_nig_direct = nig_posterior_match(n_1, true_mu, true_var)
    V01, a01, m01, b01 = p_nig_direct.V, p_nig_direct.a, m, p_nig_direct.b

    n_2 = n
    p_nig_direct = nig_posterior_match(n_2, true_mu, true_var)
    V02, a02, m02, b02 = p_nig_direct.V, p_nig_direct.a, m, p_nig_direct.b

    par_1 = (V=V01, a=a01, m=m01, b=b01)
    par_2 = (V=V02, a=a02, m=m02, b=b02)

    res = run_multiple_trials_all_tests_dist_faster_2_with_mcse(
        n_trials=N_TRIALS,
        n_randomizations=N_RANDOMIZATIONS,
        n_boot=N_BOOT,
        Tsize=Tsize,
        true_mu_1=true_mu_1,
        true_mu_0=true_mu_0,
        true_sigma=true_sigma,
        par_1=par_1,
        par_2=par_2,
        N_init=N_init,
        tp=tp,
        alpha_level=alpha_level,
        run_in=run_in,
        tpp=tpp,
        decreasing=true,
        seed=SEED,
        study_id=STUDY_ID,
        config_id=config_id
    )

    scenario_seconds = time() - t_start

    scenario_name = "tp_$(tp)_n_$(n)_m_$(m)_Ninit_$(N_init)_tpp_$(tpp)"
    push!(results, (scenario_name, tp, n, m, N_init, tpp,
                    res[1], res[2], res[3], res[4], res[5], res[6],
                    res[7], res[8],
                    res[9], res[10], res[11], res[12], res[13], res[14],
                    scenario_seconds))

    completed_ref[] += 1
    remaining   = total_scenarios - completed_ref[]
    eta_seconds = scenario_seconds * remaining
    eta_hours   = Int(floor(eta_seconds / 3600))
    eta_minutes = Int(round((eta_seconds % 3600) / 60))

    println("Completed scenario: $scenario_name | took $(round(scenario_seconds; digits=2))s | remaining: $remaining | ETA: $(eta_hours)h $(eta_minutes)m")
end

# --- Save results
res_df = DataFrame(results, [:Scenario_name, :tp, :n, :m, :N_init, :tpp,
    :ENS_H0, :ENS_HA,
    :Power_Randomization_t, :Alpha_Randomization_t,
    :Power_TTest, :Alpha_TTest, :Power_Allo, :Alpha_Allo,
    :MCSE_Power_Rand, :MCSE_Alpha_Rand,
    :MCSE_Power_TTest, :MCSE_Alpha_TTest,
    :MCSE_Power_Allo, :MCSE_Alpha_Allo,
    :Scenario_seconds])

CSV.write(OUT_CSV, res_df)


