
using Distributed, CSV, DataFrames, FastGaussQuadrature
# Workers: JULIA_NUM_WORKERS, else SLURM_CPUS_PER_TASK - 1 (one core for this
# coordinating process), else none.
const N_WORKERS = parse(Int, get(ENV, "JULIA_NUM_WORKERS",
                                 string(max(parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")) - 1, 0))))
N_WORKERS >= 0 || error("JULIA_NUM_WORKERS must be >= 0, got $N_WORKERS")
N_WORKERS > 0 && addprocs(N_WORKERS; lazy=false)
# Random streams: master seed and study id (see stream_rng in the backend).
const SEED     = 42
const STUDY_ID = 1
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
                         SMOKE ? "simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new_smoke.csv" : "simulation_prior_differences_unkv_incl_tp_2_control_prior_5000_new_new.csv")

@everywhere using DataFrames, Distributions, StatsPlots, StatsBase, Random, HypothesisTests, FastGaussQuadrature

# --- Functions on all workers
@everywhere include($FUNCTIONS_FILE)

# --- Shared parameters (the loop below sets c = tp and tpp)
@everywhere begin
    Tsize            = 140
    true_mu_1        = -0.5
    true_mu_0        = 0.0
    true_sigma       = 0.9
    N_init           = 4
    tp               = 1.0  # overridden by the c grid below
    alpha_level      = 0.025
    run_in           = 140
end

# --- NIG prior matching
@everywhere function nig_posterior_match(n::Integer, mean_true::Real, var_true::Real)
    m = mean_true
    V = n
    a = (n - 1) / 2
    b = var_true * a  # = var_true * (n - 1) / 2
    return (m=m, V=V, a=a, b=b)
end

# --- Grids: ESS_0 (n), m, c (tp)
n_values  = [2, 5, 10, 20]
m_values  = -1.8:0.225:1.8
tp_values = vcat(0.25:0.25:1.0, 1.5:0.5:3.0)
tpp_values = [0]

# --- Progress tracking
total_scenarios = length(n_values) * length(m_values) * length(tp_values) * length(tpp_values)
completed_ref = Ref(0)  # mutable counter to avoid soft-scope/global issues

# --- Results container (loosely typed to avoid Vararg placement issues)
results = Vector{Tuple}()
config_id = 0   # position in the fixed grid order, keys the random streams

for n in n_values, m in m_values, tp in tp_values, tpp in tpp_values
    global config_id += 1
    # timing start
    t_start = time()

    # loop-local names (soft scope)
    local n_1, true_mu, true_var, p_nig_direct, V01, a01, m01, b01, n_2, V02, a02, m02, b02, par_1, par_2

    n_1 = 2
    true_mu = 0.0
    true_var = 0.9^2

    p_nig_direct = nig_posterior_match(n_1, true_mu, true_var)
    V01 = p_nig_direct.V
    a01 = p_nig_direct.a
    m01 = m
    b01 = p_nig_direct.b

    n_2 = n

    p_nig_direct = nig_posterior_match(n_2, true_mu, true_var)
    V02 = p_nig_direct.V
    a02 = p_nig_direct.a
    m02 = m
    b02 = p_nig_direct.b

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

    # timing end
    scenario_seconds = time() - t_start

    scenario_name = "tp_$(tp)_n_$(n)_m_$(m02)_tpp_$(tpp)"
    push!(results, (scenario_name, tp, n, m, tpp,
                    res[1], res[2], res[3], res[4], res[5], res[6],
                    res[7], res[8],
                    res[9], res[10], res[11], res[12], res[13], res[14],
                    scenario_seconds))

    # progress & ETA
    completed_ref[] += 1
    remaining = total_scenarios - completed_ref[]
    eta_seconds = scenario_seconds * remaining
    eta_hours = Int(floor(eta_seconds / 3600))
    eta_minutes = Int(round((eta_seconds % 3600) / 60))

    println("Completed scenario: $scenario_name | took $(round(scenario_seconds; digits=2))s | remaining: $remaining | ETA: $(eta_hours)h $(eta_minutes)m")
end

# --- Save results
res_df = DataFrame(results, [:Scenario_name, :tp, :n, :m, :tpp,
    :ENS_H0, :ENS_HA,
    :Power_Randomization_t, :Alpha_Randomization_t,
    :Power_TTest, :Alpha_TTest, :Power_Allo, :Alpha_Allo,
    :MCSE_Power_Rand, :MCSE_Alpha_Rand,
    :MCSE_Power_TTest, :MCSE_Alpha_TTest,
    :MCSE_Power_Allo, :MCSE_Alpha_Allo,
    :Scenario_seconds])

CSV.write(OUT_CSV, res_df)
