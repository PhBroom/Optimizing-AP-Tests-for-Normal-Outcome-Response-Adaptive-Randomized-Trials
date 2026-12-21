using Distributed
using Distributions
using StableRNGs
using Test
using TOML

const TEST_BASE_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(TEST_BASE_DIR, "functions", "workflow.jl"))
using .LowerQWorkflow

@testset "fixed-q workflow" begin
    config = load_config()
    @test config["study_id"] == "fixed_q_certificate_validation"
    @test config["parallel"]["julia_workers"] == 199
    @test config["parallel"]["total_julia_processes"] == 200
    @test interval_values(config) == (-0.9, 0.9)
    n_points = config["certification"]["n_points"]
    @test length(certification_locations(config)) == n_points
    @test per_point_tail(config) == (config["certification"]["tail_rule"] == "neighbour_pair" ?
        config["certification"]["lipschitz_delta"] / 2 :
        config["certification"]["lipschitz_delta"] / n_points)
    @test reference_logodds(config) ≈ log(0.7823840475541493 / (1 - 0.7823840475541493))
    @test first(certification_locations(config)) == -0.9
    @test last(certification_locations(config)) == 0.9

    seeds = [
        deterministic_seed(config, :pilot),
        deterministic_seed(config, :confirmation),
        [deterministic_seed(config, :certificate, i) for i in 1:1000]...,
    ]
    @test first(seeds) == 288586938
    @test last(seeds) == 288587939
    @test length(seeds) == length(unique(seeds))
    @test minimum(seeds) > config["seeds"]["previous_study_last_evaluation_seed"]

    old_last_trial = 5771738759000500000
    first_new_trial = deterministic_seed(config, :pilot) * EVALUATION_SEED_STRIDE +
        config["critical_value"]["seed_block"] * SEED_SPACING_LOCAL + 1
    @test first_new_trial == 5771738760050500001
    @test first_new_trial > old_last_trial
    final_certificate_seed = deterministic_seed(config, :certificate, 1000)
    last_new_trial = final_certificate_seed * EVALUATION_SEED_STRIDE +
        (config["certification"]["seed_block_start"] + n_points) *
            SEED_SPACING_LOCAL + config["certification"]["trials_per_point"]
    @test last_new_trial < typemax(Int)
    # every location's trials stay inside its seed block and the evaluation stride
    @test config["certification"]["trials_per_point"] <= SEED_SPACING_LOCAL
    @test (config["certification"]["seed_block_start"] + n_points + 1) * SEED_SPACING_LOCAL <
        EVALUATION_SEED_STRIDE

    values = collect(1.0:100.0)
    result = pilot_critical_value(values, 0.03)
    @test result.target_count == 3
    @test result.realized_count == 3
    @test result.critical_value == 97.5
    @test count(value -> value > result.critical_value, values) == 3
    @test cp_bounds(0, 100, 0.01)[1] == 0.0
    @test cp_bounds(100, 100, 0.01)[2] == 1.0
    @test lowerq_probit_sawtooth_max(
        [-1.0, 1.0], [0.0, 0.0], 2.0
    ) == 2.0

    manifest = frozen_manifest(config)
    @test manifest["pilot_source"]["selected_location"] == -0.695
    @test manifest["critical_value"]["seed"] == 288586938
    @test manifest["confirmation"]["seed"] == 288586939
    @test manifest["strict_rejection_rule"] == "AP > q"

    mktempdir() do directory
        checkpoint_dir = joinpath(directory, "checkpoints")
        path = joinpath(directory, "frozen_manifest.toml")
        first_manifest = ensure_frozen_manifest(
            path, config; checkpoint_dir = checkpoint_dir
        )
        second_manifest = ensure_frozen_manifest(
            path, config; checkpoint_dir = checkpoint_dir
        )
        @test first_manifest["created_utc"] == second_manifest["created_utc"]
    end
end

@testset "study certificate equals the production helpers" begin
    workers_before = Set(workers())
    ENV["JULIA_NUM_WORKERS"] = "1"
    try
        include(WRAPPER_PATH)
        config = Config(Tsize = 140, true_sigma = 0.9)
        @test M_ap(config) == 140
        @test lipschitz_c(config) == sqrt(140) / 0.9
        # The runner and the analysis compute CERT with the study's own
        # cp_bounds and lowerq_probit_sawtooth_max, which must equal the
        # production cp_upper and probit_sawtooth_max of certification.jl.
        study_config = load_config()
        locations = certification_locations(study_config)
        lipschitz = sqrt(140) / 0.9
        rng = StableRNG(20261021)
        for trial in 1:200
            n = rand(rng, (50, 1_000, 100_000))
            tail = rand(rng, (per_point_tail(study_config), 0.025 / 720, 0.01))
            counts = [rand(rng, 0:max(1, n ÷ 20)) for _ in locations]
            study = [cp_bounds(x, n, tail)[2] for x in counts]
            @test study == [cp_upper(x, n, tail) for x in counts]
            g = [u >= 1 ? Inf : quantile(Normal(), u) for u in study]
            @test lowerq_probit_sawtooth_max(locations, g, lipschitz) ==
                probit_sawtooth_max(locations, g, lipschitz, first(locations), last(locations))
        end
        # Priors of the worker kernel equal the production nig_posterior_match.
        params = design_parameters(study_config)
        par_1, par_2 = fixedq_local_priors(params)
        for (par, ess) in ((par_1, params.ess_1), (par_2, params.ess_2))
            ref = nig_posterior_match(ess, 0.0, params.true_sigma^2)
            @test (par.V, par.a, par.b) == (ref.V, ref.a, ref.b)
        end
    finally
        added_workers = setdiff(workers(), collect(workers_before))
        isempty(added_workers) || rmprocs(added_workers)
    end
end
