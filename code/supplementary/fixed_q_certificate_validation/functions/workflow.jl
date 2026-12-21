module LowerQWorkflow

using Dates
using Distributions
using Printf
using SHA
using Sockets
using TOML

const BASE_DIR = normpath(joinpath(@__DIR__, ".."))
const CONFIG_PATH = joinpath(BASE_DIR, "production_config.toml")
const WRAPPER_PATH = joinpath(BASE_DIR, "functions", "fixed_q_validation.jl")
# The AP trial kernel and the certificate helpers are the production backends
# of code/Optimization (rerun 2026-10: log-odds AP statistic).
const OPTIMIZATION_FUNCTIONS = normpath(joinpath(BASE_DIR, "..", "..", "Optimization", "functions"))
const CANONICAL_PATH = joinpath(OPTIMIZATION_FUNCTIONS, "certification.jl")
const BACKEND_PATH = joinpath(OPTIMIZATION_FUNCTIONS, "worst_case_backend.jl")
const SIMULATION_PATH = joinpath(OPTIMIZATION_FUNCTIONS, "misspec_sim.jl")
const RUNNER_PATH = joinpath(BASE_DIR, "experiments", "run_calibration.jl")
const ANALYSIS_PATH = joinpath(BASE_DIR, "analyze", "analyze_results.jl")
const PLOT_PATH = joinpath(BASE_DIR, "analyze", "plot_results.R")
const PARENT_INPUT_DIR = joinpath(BASE_DIR, "inputs", "parent_selection")
const PARENT_MANIFEST_PATH = joinpath(PARENT_INPUT_DIR, "frozen_manifest.toml")
const PARENT_ORACLE_PATH = joinpath(PARENT_INPUT_DIR, "oracle_summary.toml")
const PARENT_CRITICAL_PATH = joinpath(PARENT_INPUT_DIR, "critical_value.toml")
const PARENT_CONFIRMATION_PATH =
    joinpath(PARENT_INPUT_DIR, "unsafe_confirmation.toml")
const CHECKPOINT_DIR = joinpath(BASE_DIR, "results", "generated", "checkpoints")
const MAX_TRIALS_PER_SEED_BLOCK = 500_000
const MAX_JULIA_SEED = 450_000_000
const SEED_SPACING_LOCAL = 500_000
const EVALUATION_SEED_STRIDE = 40_000 * SEED_SPACING_LOCAL

const SIMULATION_SOURCE_PATHS = (
    WRAPPER_PATH,
    CANONICAL_PATH,
    BACKEND_PATH,
    SIMULATION_PATH,
    @__FILE__,
    RUNNER_PATH,
    PARENT_MANIFEST_PATH,
    PARENT_ORACLE_PATH,
    PARENT_CRITICAL_PATH,
    PARENT_CONFIRMATION_PATH,
)
const PROVENANCE_PATHS = (
    SIMULATION_SOURCE_PATHS...,
    ANALYSIS_PATH,
    PLOT_PATH,
)

utc_now() = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sssZ")

function load_config(path::AbstractString = CONFIG_PATH)
    config = TOML.parsefile(path)
    validate_config(config)
    config["_config_path"] = abspath(path)
    return config
end

function validate_config(config::AbstractDict)
    design = config["design"]
    source = config["pilot_source"]
    pilot = config["critical_value"]
    confirmation = config["confirmation"]
    certification = config["certification"]
    parallel = config["parallel"]
    seeds = config["seeds"]

    2 <= Int(design["N_init"]) <= Int(design["Tsize"]) ||
        error("N_init must lie in [2, Tsize]")
    iseven(Int(design["N_init"])) || error("N_init must be even")
    Float64(design["true_sigma"]) > 0 || error("true_sigma must be positive")
    Float64(design["k"]) > 0 || error("k must be positive")
    0 < Float64(design["alpha_target"]) < 1 ||
        error("alpha_target must lie in (0, 1)")
    isapprox(Float64(design["k"]), 1.0; atol = 1e-12, rtol = 0) ||
        error("the frozen AP backend currently requires k=1")

    location = Float64(pilot["selected_location"])
    radius = Float64(design["k"]) * Float64(design["true_sigma"])
    -radius <= location <= radius || error("selected location is outside H0")
    isapprox(location, Float64(source["selected_location"]); atol = 1e-15, rtol = 0) ||
        error("pilot location differs from the archived discovery location")
    target = Float64(pilot["target_rejection_rate"])
    Float64(design["alpha_target"]) < target < 0.1 ||
        error("target rejection rate must be slightly above alpha")
    pilot["method"] == "fixed_location_empirical_target_quantile" ||
        error("unsupported critical-value method")
    Bool(confirmation["no_repeat"]) || error("confirmation must be one-shot")
    0 < Float64(confirmation["one_sided_tail"]) < 1 ||
        error("invalid confirmation tail")
    Float64(design["alpha_target"]) < Float64(confirmation["upper_guardrail"]) < 0.1 ||
        error("invalid confirmation upper guardrail")

    for (section, key) in (
        (pilot, "trials"),
        (confirmation, "trials"),
        (certification, "trials_per_point"),
    )
        1 <= Int(section[key]) <= MAX_TRIALS_PER_SEED_BLOCK ||
            error("$key must lie in [1, $MAX_TRIALS_PER_SEED_BLOCK]")
    end
    target_count = round(Int, target * Int(pilot["trials"]))
    1 <= target_count < Int(pilot["trials"]) || error("invalid pilot target count")
    Int(certification["n_points"]) >= 2 ||
        error("certification grid needs at least two points")
    repetitions = Int(certification["repetitions"])
    repetitions >= 1 || error("invalid number of repetitions")
    0 < Float64(certification["lipschitz_delta"]) < 1 ||
        error("invalid Lipschitz delta")
    certification["tail_rule"] in ("neighbour_pair", "union") ||
        error("certification.tail_rule must be neighbour_pair or union")
    Int(pilot["seed_block"]) == 101 || error("unexpected pilot seed block")
    Int(confirmation["seed_block"]) == 38_000 ||
        error("unexpected confirmation seed block")
    Int(certification["seed_block_start"]) == 5_000 ||
        error("unexpected certificate seed block")
    Int(parallel["julia_workers"]) + 1 ==
        Int(parallel["total_julia_processes"]) ||
        error("total Julia processes must equal master plus workers")

    first_seed = Int(seeds["first_evaluation_seed"])
    old_last = Int(seeds["previous_study_last_evaluation_seed"])
    first_seed == old_last + 1 || error("new seed namespace is not contiguous")
    first_seed + 1 + repetitions <= MAX_JULIA_SEED ||
        error("evaluation seeds exceed supported range")
    expected_parent_hashes = (
        (PARENT_MANIFEST_PATH, source["parent_manifest_hash"]),
        (PARENT_ORACLE_PATH, source["parent_oracle_summary_hash"]),
        (PARENT_CRITICAL_PATH, source["parent_critical_checkpoint_hash"]),
        (PARENT_CONFIRMATION_PATH, source["parent_failed_confirmation_hash"]),
    )
    for (path, expected_hash) in expected_parent_hashes
        isfile(path) || error("missing frozen parent input: $path")
        file_hash(path) == expected_hash || error("parent input hash mismatch: $path")
    end
    return nothing
end

# Per-location Clopper-Pearson tail of one fixed-q certificate (K = 1).
# neighbour_pair: only the two locations around the maximiser must be covered
# (neighbour argument, supplement sec:cert_fixed_crit), so delta/2.
# union: delta/n_points over all locations.
function per_point_tail(config::AbstractDict)
    settings = config["certification"]
    delta = Float64(settings["lipschitz_delta"])
    return settings["tail_rule"] == "neighbour_pair" ? delta / 2 :
        delta / Int(settings["n_points"])
end

# The parent study's critical value is on the probability scale of the old AP
# statistic. The rerun statistic is its log-odds, a monotone transform.
function reference_logodds(config::AbstractDict)
    r = Float64(config["pilot_source"]["reference_critical_value"])
    return log(r / (1 - r))
end

function scientific_payload(config::AbstractDict)
    return Dict(
        String(key) => value for (key, value) in config
        if !startswith(String(key), "_") && key != "parallel"
    )
end

function toml_bytes(payload::AbstractDict)
    io = IOBuffer()
    TOML.print(io, payload; sorted = true)
    return take!(io)
end

config_signature(config::AbstractDict) =
    "sha256:" * bytes2hex(sha256(toml_bytes(scientific_payload(config))))
file_hash(path::AbstractString) = "sha256:" * bytes2hex(open(sha256, path))

function source_signature()
    ctx = SHA2_256_CTX()
    for path in SIMULATION_SOURCE_PATHS
        update!(ctx, codeunits(relpath(path, BASE_DIR)))
        update!(ctx, read(path))
    end
    return "sha256:" * bytes2hex(digest!(ctx))
end

source_hashes() = Dict(
    relpath(path, BASE_DIR) => file_hash(path) for path in PROVENANCE_PATHS
)

function deterministic_seed(config::AbstractDict, stage::Symbol, index::Int = 0)
    first = Int(config["seeds"]["first_evaluation_seed"])
    repetitions = Int(config["certification"]["repetitions"])
    stage == :pilot && index == 0 && return first
    stage == :confirmation && index == 0 && return first + 1
    stage == :certificate && 1 <= index <= repetitions && return first + 1 + index
    error("invalid deterministic seed identity: $stage[$index]")
end

function interval_values(config::AbstractDict)
    design = config["design"]
    radius = Float64(design["k"]) * Float64(design["true_sigma"])
    return (-radius, radius)
end

function certification_locations(config::AbstractDict)
    lo, hi = interval_values(config)
    return collect(range(lo, hi; length = Int(config["certification"]["n_points"])))
end

critical_checkpoint_path(checkpoint_dir::AbstractString = CHECKPOINT_DIR) =
    joinpath(checkpoint_dir, "critical_value.toml")
confirmation_checkpoint_path(checkpoint_dir::AbstractString = CHECKPOINT_DIR) =
    joinpath(checkpoint_dir, "unsafe_confirmation.toml")
certificate_checkpoint_path(index::Integer, checkpoint_dir::AbstractString = CHECKPOINT_DIR) =
    joinpath(checkpoint_dir, "certifications", @sprintf("rep_%04d.toml", index))

function sync_file(io::IOStream)
    if Sys.isunix()
        ccall(:fsync, Cint, (Cint,), fd(io)) == 0 || error("fsync failed")
    end
    return nothing
end

function atomic_write_toml(path::AbstractString, payload::AbstractDict)
    mkpath(dirname(path))
    temporary = joinpath(
        dirname(path),
        "." * basename(path) * ".$(gethostname()).$(getpid()).$(time_ns()).tmp",
    )
    open(temporary, "w") do io
        TOML.print(io, payload; sorted = true)
        write(io, '\n')
        flush(io)
        sync_file(io)
    end
    mv(temporary, path; force = true)
    return path
end

function atomic_write_text(path::AbstractString, text::AbstractString)
    mkpath(dirname(path))
    temporary = joinpath(
        dirname(path),
        "." * basename(path) * ".$(gethostname()).$(getpid()).$(time_ns()).tmp",
    )
    open(temporary, "w") do io
        write(io, text)
        flush(io)
        sync_file(io)
    end
    mv(temporary, path; force = true)
    return path
end

function read_compatible_checkpoint(path, config, expected_kind, expected_index)
    isfile(path) || return nothing
    payload = TOML.parsefile(path)
    valid = (
        get(payload, "status", "") == "complete" &&
        get(payload, "kind", "") == expected_kind &&
        Int(get(payload, "index", -1)) == Int(expected_index) &&
        get(payload, "config_signature", "") == config_signature(config) &&
        get(payload, "source_signature", "") == source_signature()
    )
    valid || error("incompatible checkpoint: $path")
    return payload
end

# SHA256 of the manifests on the load path (the Julia project the run uses,
# stacked on the default environment), for the checkpoint metadata.
function environment_manifests()
    manifests = Dict{String,Any}()
    for env in Base.load_path()
        project = Base.env_project_file(env)
        project isa String || continue
        manifest = Base.project_file_manifest_path(project)
        manifests[project] = manifest === nothing || !isfile(manifest) ? "none" :
            file_hash(manifest)
    end
    return manifests
end

function runtime_metadata()
    return Dict(
        "julia_manifests" => environment_manifests(),
        "created_utc" => utc_now(),
        "hostname" => gethostname(),
        "julia_version" => string(VERSION),
        "kernel" => string(Sys.KERNEL),
        "architecture" => string(Sys.ARCH),
        "wrapper_hash" => file_hash(WRAPPER_PATH),
        "canonical_certificate_hash" => file_hash(CANONICAL_PATH),
        "transitive_backend_hash" => file_hash(BACKEND_PATH),
        "ap_simulation_hash" => file_hash(SIMULATION_PATH),
    )
end

function design_parameters(config::AbstractDict)
    design = config["design"]
    return (
        mu_prior = Float64(design["mu_prior"]),
        N_init = Int(design["N_init"]),
        tp = Float64(design["tp"]),
        k = Float64(design["k"]),
        ess_1 = Int(design["prior_ess_1"]),
        ess_2 = Int(design["prior_ess_2"]),
        Tsize = Int(design["Tsize"]),
        run_in = Int(design["run_in"]),
        true_sigma = Float64(design["true_sigma"]),
        alpha_target = Float64(design["alpha_target"]),
        true_gap = Float64(design["true_gap"]),
    )
end

function cp_bounds(x::Integer, n::Integer, tail::Real)
    0 <= x <= n || error("invalid binomial count")
    n >= 1 || error("invalid binomial budget")
    0 < tail < 1 || error("invalid binomial tail")
    lower = x == 0 ? 0.0 : quantile(Beta(x, n - x + 1), Float64(tail))
    upper = x == n ? 1.0 : quantile(Beta(x + 1, n - x), 1 - Float64(tail))
    return lower, upper
end

function lowerq_probit_sawtooth_max(locations, probit_upper, lipschitz)
    length(locations) >= 2 || error("at least two locations required")
    length(locations) == length(probit_upper) || error("length mismatch")
    any(isinf, probit_upper) && return Inf
    order = sortperm(locations)
    x = locations[order]
    g = probit_upper[order]
    hull = max(g[1], g[end])
    for index in 1:(length(x) - 1)
        candidate = 0.5 * (g[index] + g[index + 1]) +
            0.5 * lipschitz * (x[index + 1] - x[index])
        hull = max(hull, candidate)
    end
    return hull
end

function pilot_critical_value(values::Vector{Float64}, target_rate::Float64)
    n = length(values)
    n >= 2 || error("pilot needs at least two values")
    target_count = round(Int, target_rate * n)
    1 <= target_count < n || error("invalid target count")
    ordered = sort(values)
    lower_order_statistic = ordered[n - target_count]
    upper_order_statistic = ordered[n - target_count + 1]
    lower_order_statistic < upper_order_statistic ||
        error("pilot threshold is tied; target exceedance count is ambiguous")
    critical_value = 0.5 * (lower_order_statistic + upper_order_statistic)
    realized_count = count(value -> value > critical_value, values)
    realized_count == target_count || error("pilot target-count reconstruction failed")
    return (
        critical_value = critical_value,
        target_count = target_count,
        realized_count = realized_count,
        lower_order_statistic = lower_order_statistic,
        upper_order_statistic = upper_order_statistic,
    )
end

function validate_critical_payload(config, payload)
    settings = config["critical_value"]
    source = config["pilot_source"]
    n = Int(settings["trials"])
    target = Float64(settings["target_rejection_rate"])
    target_count = round(Int, target * n)
    q = Float64(get(payload, "critical_value", NaN))
    valid = (
        Int(get(payload, "trials", -1)) == n &&
        Int(get(payload, "target_exceedance_count", -1)) == target_count &&
        Int(get(payload, "realized_exceedance_count", -1)) == target_count &&
        isapprox(Float64(get(payload, "selected_location", NaN)), Float64(settings["selected_location"]); atol = 1e-15, rtol = 0) &&
        isapprox(Float64(get(payload, "target_rejection_rate", NaN)), target; atol = 1e-15, rtol = 0) &&
        Int(get(payload, "seed", -1)) == deterministic_seed(config, :pilot) &&
        Int(get(payload, "seed_block", -1)) == Int(settings["seed_block"]) &&
        0 < q < reference_logodds(config) &&      # log-odds scale, 0 is probability 0.5
        Float64(get(payload, "lower_order_statistic", Inf)) < q <
            Float64(get(payload, "upper_order_statistic", -Inf))
    )
    valid || error("invalid critical-value checkpoint")
    return nothing
end

function validate_confirmation_payload(config, payload, q)
    settings = config["confirmation"]
    n = Int(settings["trials"])
    tail = Float64(settings["one_sided_tail"])
    count = Int(get(payload, "exceedance_count", -1))
    lower, upper = 0 <= count <= n ? cp_bounds(count, n, tail) : (NaN, NaN)
    alpha = Float64(config["design"]["alpha_target"])
    guardrail = Float64(settings["upper_guardrail"])
    valid = (
        Int(get(payload, "trials", -1)) == n &&
        Int(get(payload, "seed", -1)) == deterministic_seed(config, :confirmation) &&
        Int(get(payload, "seed_block", -1)) == Int(settings["seed_block"]) &&
        isapprox(Float64(get(payload, "critical_value", NaN)), q; atol = 1e-15, rtol = 0) &&
        isapprox(Float64(get(payload, "selected_location", NaN)), Float64(config["critical_value"]["selected_location"]); atol = 1e-15, rtol = 0) &&
        isapprox(Float64(get(payload, "one_sided_tail", NaN)), tail; atol = 1e-15, rtol = 0) &&
        isapprox(Float64(get(payload, "rejection_rate", NaN)), count / n; atol = 1e-15, rtol = 0) &&
        isapprox(Float64(get(payload, "one_sided_cp_lower", NaN)), lower; atol = 1e-12, rtol = 0) &&
        isapprox(Float64(get(payload, "one_sided_cp_upper", NaN)), upper; atol = 1e-12, rtol = 0) &&
        Bool(get(payload, "unsafe_confirmed", false)) == (lower > alpha) &&
        Bool(get(payload, "slightly_unsafe_confirmed", false)) ==
            (lower > alpha && upper < guardrail) &&
        Bool(get(payload, "no_repeat", false))
    )
    valid || error("invalid unsafe-confirmation checkpoint")
    return nothing
end

function frozen_manifest(config)
    repetitions = Int(config["certification"]["repetitions"])
    certificate_seeds = [
        deterministic_seed(config, :certificate, index) for index in 1:repetitions
    ]
    all_seeds = [
        deterministic_seed(config, :pilot),
        deterministic_seed(config, :confirmation),
        certificate_seeds...,
    ]
    length(all_seeds) == length(unique(all_seeds)) || error("seed collision")
    minimum(all_seeds) > Int(config["seeds"]["previous_study_last_evaluation_seed"]) ||
        error("cross-study seed collision")
    return Dict(
        "schema_version" => "1.0",
        "study_id" => config["study_id"],
        "config_signature" => config_signature(config),
        "source_signature" => source_signature(),
        "config_path" => relpath(config["_config_path"], BASE_DIR),
        "strict_rejection_rule" => "AP > q",
        "created_utc" => utc_now(),
        "source_hashes" => source_hashes(),
        "design" => config["design"],
        "pilot_source" => config["pilot_source"],
        "critical_value" => merge(deepcopy(config["critical_value"]), Dict(
            "seed" => deterministic_seed(config, :pilot),
            "seed_spacing" => SEED_SPACING_LOCAL,
        )),
        "confirmation" => merge(deepcopy(config["confirmation"]), Dict(
            "selected_location" => config["critical_value"]["selected_location"],
            "seed" => deterministic_seed(config, :confirmation),
            "seed_spacing" => SEED_SPACING_LOCAL,
        )),
        "certification" => merge(deepcopy(config["certification"]), Dict(
            "locations" => certification_locations(config),
            "seeds" => certificate_seeds,
            "seed_block_formula" => "5000 + one_based_location_index",
            "per_point_tail" => per_point_tail(config),
            "seed_spacing" => SEED_SPACING_LOCAL,
        )),
    )
end

function directory_has_files(path)
    isdir(path) || return false
    for (_, _, files) in walkdir(path)
        isempty(files) || return true
    end
    return false
end

function ensure_frozen_manifest(path, config; checkpoint_dir = nothing)
    candidate = frozen_manifest(config)
    if isfile(path)
        stored = TOML.parsefile(path)
        valid = (
            get(stored, "schema_version", "") == candidate["schema_version"] &&
            get(stored, "study_id", "") == candidate["study_id"] &&
            get(stored, "config_signature", "") == candidate["config_signature"] &&
            get(stored, "source_signature", "") == candidate["source_signature"]
        )
        valid || error("existing frozen manifest is incompatible")
        return stored
    end
    checkpoint_dir !== nothing && directory_has_files(checkpoint_dir) &&
        error("checkpoints exist without a frozen manifest")
    atomic_write_toml(path, candidate)
    return candidate
end

function csv_escape(value)
    value_string = string(value)
    if occursin(',', value_string) || occursin('"', value_string) || occursin('\n', value_string)
        return "\"" * replace(value_string, "\"" => "\"\"") * "\""
    end
    return value_string
end

function atomic_write_csv(path, header::Vector{String}, rows)
    io = IOBuffer()
    println(io, join(csv_escape.(header), ","))
    for row in rows
        println(io, join(csv_escape.([row[name] for name in header]), ","))
    end
    return atomic_write_text(path, String(take!(io)))
end

export BASE_DIR, CONFIG_PATH, WRAPPER_PATH, OPTIMIZATION_FUNCTIONS,
    CANONICAL_PATH, BACKEND_PATH, SIMULATION_PATH, RUNNER_PATH,
    ANALYSIS_PATH, PLOT_PATH, per_point_tail, reference_logodds,
    PARENT_INPUT_DIR, PARENT_MANIFEST_PATH, PARENT_ORACLE_PATH,
    PARENT_CRITICAL_PATH, PARENT_CONFIRMATION_PATH, CHECKPOINT_DIR,
    MAX_TRIALS_PER_SEED_BLOCK, SEED_SPACING_LOCAL,
    EVALUATION_SEED_STRIDE, utc_now, load_config, validate_config,
    config_signature, source_signature, source_hashes, file_hash,
    deterministic_seed, interval_values, certification_locations,
    critical_checkpoint_path, confirmation_checkpoint_path,
    certificate_checkpoint_path, atomic_write_toml, atomic_write_text,
    atomic_write_csv, read_compatible_checkpoint, runtime_metadata,
    design_parameters, cp_bounds, lowerq_probit_sawtooth_max,
    pilot_critical_value, validate_critical_payload,
    validate_confirmation_payload, frozen_manifest, ensure_frozen_manifest

end
