#!/usr/bin/env julia

using Distributed
using Distributions
using LinearAlgebra
using Printf
using Statistics
using TOML

const STUDY_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(STUDY_DIR, "functions", "workflow.jl"))
using .LowerQWorkflow

function parse_arguments(args)
    options = Dict{String,Any}(
        "config" => CONFIG_PATH,
        "stage" => "all",
        "checkpoint_dir" => CHECKPOINT_DIR,
        "workers" => nothing,
        "first_repetition" => 1,
        "last_repetition" => nothing,
    )
    index = 1
    while index <= length(args)
        argument = args[index]
        argument in (
            "--config", "--stage", "--checkpoint-dir", "--workers",
            "--first-repetition", "--last-repetition",
        ) || error("unknown argument: $argument")
        index < length(args) || error("missing value after $argument")
        key = replace(argument, "--" => "", "-" => "_")
        raw = args[index + 1]
        options[key] = argument in (
            "--workers", "--first-repetition", "--last-repetition"
        ) ? parse(Int, raw) : raw
        index += 2
    end
    options["stage"] in ("all", "pilot", "confirmation", "certificates") ||
        error("--stage must be all, pilot, confirmation, or certificates")
    return options
end

function ensure_workers(requested::Int)
    requested >= 1 || error("at least one Julia worker is required")
    existing = nprocs() == 1 ? Int[] : workers()
    if length(existing) < requested
        # Workers use the master's Julia project (run with
        # --project=code/Optimization/.venv/julia_env, see the SLURM script).
        project = Base.active_project()
        addprocs(
            requested - length(existing);
            exeflags = project === nothing ? "--threads=1" :
                "--project=$(project) --threads=1",
        )
    end
    selected = workers()[1:requested]
    for worker in selected
        remotecall_wait(Core.eval, worker, Main, :(using LinearAlgebra))
        remotecall_wait(
            Core.eval, worker, Main, :(LinearAlgebra.BLAS.set_num_threads(1))
        )
    end
    return selected
end

function common_payload(config, kind::String, index::Int, metadata)
    return Dict(
        "status" => "complete",
        "kind" => kind,
        "index" => index,
        "config_signature" => config_signature(config),
        "source_signature" => source_signature(),
        "metadata" => metadata,
        "completed_utc" => utc_now(),
    )
end

function ensure_locked_q_manifest(config, results_dir, q, critical_path)
    path = joinpath(results_dir, "locked_q_manifest.toml")
    candidate = Dict(
        "schema_version" => "1.0",
        "study_id" => config["study_id"],
        "config_signature" => config_signature(config),
        "source_signature" => source_signature(),
        "critical_value" => q,
        "selected_location" => config["critical_value"]["selected_location"],
        "critical_checkpoint_hash" => file_hash(critical_path),
        "frozen_manifest_hash" =>
            file_hash(joinpath(results_dir, "frozen_manifest.toml")),
        "locked_utc" => utc_now(),
    )
    if isfile(path)
        stored = TOML.parsefile(path)
        for key in (
            "schema_version", "study_id", "config_signature", "source_signature",
            "critical_value", "selected_location", "critical_checkpoint_hash",
            "frozen_manifest_hash",
        )
            haskey(stored, key) || error("locked-q manifest lacks $key")
            observed = stored[key]
            expected = candidate[key]
            valid = if observed isa Real && expected isa Real
                isapprox(Float64(observed), Float64(expected); atol = 1e-15, rtol = 0)
            else
                observed == expected
            end
            valid || error("locked-q manifest mismatch for $key")
        end
        return stored
    end
    atomic_write_toml(path, candidate)
    return candidate
end

function run_remote_tasks(tasks, worker_ids, remote_function, handler; label)
    isempty(tasks) && return println("[$label] complete; no pending tasks")
    active_workers = worker_ids[1:min(length(worker_ids), length(tasks))]
    jobs = Channel{Any}(length(tasks) + length(active_workers))
    results = Channel{Any}(length(tasks))
    foreach(task -> put!(jobs, task), tasks)
    foreach(_ -> put!(jobs, nothing), active_workers)
    started = time()

    coordinator = @async begin
        @sync for worker in active_workers
            @async begin
                while true
                    task = take!(jobs)
                    task === nothing && break
                    task_started = time()
                    try
                        result = remotecall_fetch(remote_function, worker, task)
                        put!(results, (
                            ok = true, task = task, result = result,
                            runtime = time() - task_started, error = "",
                        ))
                    catch exception
                        put!(results, (
                            ok = false, task = task, result = nothing,
                            runtime = time() - task_started,
                            error = sprint(showerror, exception, catch_backtrace()),
                        ))
                    end
                end
            end
        end
    end

    failures = String[]
    for completed in 1:length(tasks)
        record = take!(results)
        elapsed = time() - started
        rate = completed / max(elapsed, eps())
        eta_minutes = (length(tasks) - completed) / rate / 60
        if record.ok
            handler(record.task, record.result, record.runtime)
            @printf(
                "[%s %d/%d] task=%s runtime=%.1fs rate=%.4f/s ETA=%.1fmin\n",
                label, completed, length(tasks), string(record.task.index),
                record.runtime, rate, eta_minutes,
            )
        else
            push!(failures, "task $(record.task.index): $(record.error)")
            @printf(
                "[%s %d/%d] FAILED task=%s\n%s\n",
                label, completed, length(tasks), string(record.task.index),
                record.error,
            )
        end
        flush(stdout)
    end
    wait(coordinator)
    isempty(failures) || error(join(failures, "\n"))
    return nothing
end

function run_pilot(config, checkpoint_dir, worker_id, params, metadata)
    path = critical_checkpoint_path(checkpoint_dir)
    payload = read_compatible_checkpoint(path, config, "critical_value", 0)
    if payload !== nothing
        validate_critical_payload(config, payload)
        return payload
    end
    settings = config["critical_value"]
    seed = deterministic_seed(config, :pilot)
    task = (
        index = 0,
        params = params,
        location = Float64(settings["selected_location"]),
        n_trials = Int(settings["trials"]),
        seed_base = seed * CERT_SEED_STRIDE,
        seed_block = Int(settings["seed_block"]),
        seed_spacing = SEED_SPACING,
    )
    @printf(
        "[pilot] c*=%.6f target=%.6f trials=%d seed=%d\n",
        task.location, Float64(settings["target_rejection_rate"]),
        task.n_trials, seed,
    )
    flush(stdout)
    started = time()
    values = remotecall_fetch(fixedq_statistics_task, worker_id, task)
    runtime = time() - started
    result = pilot_critical_value(
        values, Float64(settings["target_rejection_rate"])
    )
    q = result.critical_value
    q < reference_logodds(config) ||
        error("the realized pilot q is not below the parent critical value (log-odds scale)")
    first_simulation_seed = task.seed_base + task.seed_block * SEED_SPACING + 1
    payload = merge(common_payload(config, "critical_value", 0, metadata), Dict(
        "critical_value" => q,
        "selected_location" => task.location,
        "target_rejection_rate" => Float64(settings["target_rejection_rate"]),
        "target_exceedance_count" => result.target_count,
        "realized_exceedance_count" => result.realized_count,
        "realized_rejection_rate" => result.realized_count / task.n_trials,
        "lower_order_statistic" => result.lower_order_statistic,
        "upper_order_statistic" => result.upper_order_statistic,
        "reference_critical_value" =>
            Float64(config["pilot_source"]["reference_critical_value"]),
        "trials" => task.n_trials,
        "seed" => seed,
        "seed_block" => task.seed_block,
        "seed_spacing" => SEED_SPACING,
        "first_simulation_seed" => first_simulation_seed,
        "last_simulation_seed" => first_simulation_seed + task.n_trials - 1,
        "runtime_seconds" => runtime,
    ))
    atomic_write_toml(path, payload)
    validate_critical_payload(config, payload)
    @printf(
        "[pilot] frozen q=%.12g (parent q on the log-odds scale=%.12g) runtime=%.1fs\n",
        q, reference_logodds(config), runtime,
    )
    return payload
end

function run_confirmation(config, checkpoint_dir, worker_id, params, q, metadata)
    path = confirmation_checkpoint_path(checkpoint_dir)
    payload = read_compatible_checkpoint(path, config, "unsafe_confirmation", 0)
    if payload !== nothing
        validate_confirmation_payload(config, payload, q)
        Bool(payload["slightly_unsafe_confirmed"]) || error(
            "the one-shot confirmation did not establish slight unsafety; " *
            "it will not be repeated"
        )
        return payload
    end
    settings = config["confirmation"]
    seed = deterministic_seed(config, :confirmation)
    task = (
        index = 0,
        params = params,
        location = Float64(config["critical_value"]["selected_location"]),
        critical_value = q,
        n_trials = Int(settings["trials"]),
        seed_base = seed * CERT_SEED_STRIDE,
        seed_block = Int(settings["seed_block"]),
        seed_spacing = SEED_SPACING,
    )
    @printf(
        "[confirmation] c*=%.6f q=%.12g trials=%d seed=%d\n",
        task.location, q, task.n_trials, seed,
    )
    flush(stdout)
    started = time()
    count = remotecall_fetch(fixedq_oracle_task, worker_id, task)
    runtime = time() - started
    tail = Float64(settings["one_sided_tail"])
    lower, upper = cp_bounds(count, task.n_trials, tail)
    rate = count / task.n_trials
    alpha = Float64(config["design"]["alpha_target"])
    guardrail = Float64(settings["upper_guardrail"])
    unsafe = lower > alpha
    slight = unsafe && upper < guardrail
    first_simulation_seed = task.seed_base + task.seed_block * SEED_SPACING + 1
    payload = merge(
        common_payload(config, "unsafe_confirmation", 0, metadata),
        Dict(
            "critical_value" => q,
            "selected_location" => task.location,
            "trials" => task.n_trials,
            "exceedance_count" => count,
            "rejection_rate" => rate,
            "one_sided_tail" => tail,
            "one_sided_cp_lower" => lower,
            "one_sided_cp_upper" => upper,
            "alpha_target" => alpha,
            "upper_guardrail" => guardrail,
            "unsafe_confirmed" => unsafe,
            "slightly_unsafe_confirmed" => slight,
            "no_repeat" => true,
            "seed" => seed,
            "seed_block" => task.seed_block,
            "seed_spacing" => SEED_SPACING,
            "first_simulation_seed" => first_simulation_seed,
            "last_simulation_seed" =>
                first_simulation_seed + task.n_trials - 1,
            "runtime_seconds" => runtime,
        ),
    )
    atomic_write_toml(path, payload)
    validate_confirmation_payload(config, payload, q)
    @printf(
        "[confirmation] count=%d rate=%.6f lower99=%.6f upper99=%.6f slight=%s runtime=%.1fs\n",
        count, rate, lower, upper, string(slight), runtime,
    )
    slight || error(
        "the one-shot confirmation did not establish 0.025 < alpha(c*) < 0.030; " *
        "no repeat is permitted"
    )
    return payload
end

function pending_certificates(config, checkpoint_dir, q, params, first_rep, last_rep)
    settings = config["certification"]
    locations = certification_locations(config)
    tasks = NamedTuple[]
    for repetition in first_rep:last_rep
        path = certificate_checkpoint_path(repetition, checkpoint_dir)
        payload = read_compatible_checkpoint(
            path, config, "certificate", repetition
        )
        if payload === nothing
            seed = deterministic_seed(config, :certificate, repetition)
            push!(tasks, (
                index = repetition,
                params = params,
                critical_value = q,
                locations = locations,
                n_trials = Int(settings["trials_per_point"]),
                delta = Float64(settings["lipschitz_delta"]),
                seed_base = seed * CERT_SEED_STRIDE,
                seed_block = Int(settings["seed_block_start"]),
                seed_spacing = SEED_SPACING,
                seed = seed,
            ))
        elseif !isapprox(Float64(payload["critical_value"]), q; atol = 1e-15, rtol = 0)
            error("critical-value mismatch in certificate $repetition")
        end
    end
    return tasks
end

function certificate_from_counts(config, q, locations, counts, n_trials, delta)
    length(locations) == length(counts) || error("certificate count mismatch")
    all(count -> 0 <= count <= n_trials, counts) || error("invalid count")
    tail = per_point_tail(config)
    cp_uppers = [cp_bounds(count, n_trials, tail)[2] for count in counts]
    probit_uppers = [
        upper >= 1 ? Inf : quantile(Normal(), upper) for upper in cp_uppers
    ]
    lipschitz = sqrt(Int(config["design"]["Tsize"])) /
        Float64(config["design"]["true_sigma"])
    hull = lowerq_probit_sawtooth_max(locations, probit_uppers, lipschitz)
    certificate = isinf(hull) ? 1.0 : cdf(Normal(), hull)
    return (
        CERT = certificate,
        pass = certificate <= Float64(config["design"]["alpha_target"]),
        cp_uppers = cp_uppers,
        per_point_tail = tail,
        lipschitz = lipschitz,
        critical_value = q,
    )
end

function run_certificates(
    config, checkpoint_dir, worker_ids, q, params, metadata, first_rep, last_rep
)
    tasks = pending_certificates(
        config, checkpoint_dir, q, params, first_rep, last_rep
    )
    println("[certificate] $(length(tasks)) pending in $first_rep:$last_rep")
    locations = certification_locations(config)
    run_remote_tasks(
        tasks,
        worker_ids,
        fixedq_certificate_task,
        function (task, counts, runtime)
            result = certificate_from_counts(
                config, q, locations, counts, task.n_trials, task.delta
            )
            first_seed = task.seed_base +
                (task.seed_block + 1) * SEED_SPACING + 1
            last_seed = task.seed_base +
                (task.seed_block + length(locations)) * SEED_SPACING +
                task.n_trials
            payload = merge(
                common_payload(config, "certificate", task.index, metadata),
                Dict(
                    "critical_value" => q,
                    "CERT" => result.CERT,
                    "cert_pass" => result.pass,
                    "exceedance_counts" => counts,
                    "cp_upper_bounds" => result.cp_uppers,
                    "n_points" => length(locations),
                    "trials_per_point" => task.n_trials,
                    "lipschitz_delta" => task.delta,
                    "per_point_delta" => result.per_point_tail,
                    "lipschitz_constant" => result.lipschitz,
                    "seed" => task.seed,
                    "seed_block_start" => task.seed_block,
                    "seed_spacing" => SEED_SPACING,
                    "first_simulation_seed" => first_seed,
                    "last_simulation_seed" => last_seed,
                    "runtime_seconds" => runtime,
                ),
            )
            atomic_write_toml(
                certificate_checkpoint_path(task.index, checkpoint_dir), payload
            )
        end;
        label = "certificate",
    )
end

function main()
    options = parse_arguments(ARGS)
    config = load_config(String(options["config"]))
    checkpoint_dir = abspath(String(options["checkpoint_dir"]))
    results_dir = dirname(checkpoint_dir)
    mkpath(checkpoint_dir)
    frozen_path = joinpath(results_dir, "frozen_manifest.toml")
    ensure_frozen_manifest(
        frozen_path,
        config;
        checkpoint_dir = checkpoint_dir,
    )

    requested_workers = isnothing(options["workers"]) ?
        Int(config["parallel"]["julia_workers"]) : Int(options["workers"])
    workers_before = Set(workers())
    try
        worker_ids = ensure_workers(requested_workers)
        include(WRAPPER_PATH)
        CERT_SEED_STRIDE == EVALUATION_SEED_STRIDE || error("seed stride mismatch")
        SEED_SPACING == SEED_SPACING_LOCAL || error("seed spacing mismatch")
        metadata = runtime_metadata()
        metadata["frozen_manifest_hash"] = file_hash(frozen_path)
        params = design_parameters(config)

        q_payload = read_compatible_checkpoint(
            critical_checkpoint_path(checkpoint_dir), config, "critical_value", 0
        )
        if options["stage"] in ("all", "pilot")
            q_payload = run_pilot(
                config, checkpoint_dir, worker_ids[1], params, metadata
            )
        end
        q_payload === nothing && error("pilot checkpoint required")
        validate_critical_payload(config, q_payload)
        q = Float64(q_payload["critical_value"])
        locked = ensure_locked_q_manifest(
            config, results_dir, q, critical_checkpoint_path(checkpoint_dir)
        )
        metadata["locked_q_manifest_hash"] =
            file_hash(joinpath(results_dir, "locked_q_manifest.toml"))

        confirmation = read_compatible_checkpoint(
            confirmation_checkpoint_path(checkpoint_dir),
            config,
            "unsafe_confirmation",
            0,
        )
        if options["stage"] in ("all", "confirmation")
            confirmation = run_confirmation(
                config, checkpoint_dir, worker_ids[1], params, q, metadata
            )
        end

        if options["stage"] in ("all", "certificates")
            confirmation === nothing && error("confirmation checkpoint required")
            validate_confirmation_payload(config, confirmation, q)
            Bool(confirmation["slightly_unsafe_confirmed"]) ||
                error("slight unsafety was not independently confirmed")
            total = Int(config["certification"]["repetitions"])
            first_rep = Int(options["first_repetition"])
            last_rep = isnothing(options["last_repetition"]) ?
                total : Int(options["last_repetition"])
            1 <= first_rep <= last_rep <= total || error("invalid repetition range")
            run_certificates(
                config, checkpoint_dir, worker_ids, q, params, metadata,
                first_rep, last_rep,
            )
        end
        println("Run complete: $results_dir")
    finally
        added_workers = setdiff(workers(), collect(workers_before))
        isempty(added_workers) || rmprocs(added_workers)
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
