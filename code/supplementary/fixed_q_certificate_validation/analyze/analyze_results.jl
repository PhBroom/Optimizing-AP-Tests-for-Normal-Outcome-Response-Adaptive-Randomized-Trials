#!/usr/bin/env julia

using Distributions
using Printf
using Statistics
using TOML

const STUDY_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(STUDY_DIR, "functions", "workflow.jl"))
using .LowerQWorkflow

function parse_arguments(args)
    options = Dict{String,Any}(
        "config" => CONFIG_PATH,
        "checkpoint_dir" => CHECKPOINT_DIR,
        "results_dir" => joinpath(STUDY_DIR, "results", "generated"),
        "generated_dir" => joinpath(STUDY_DIR, "results", "generated", "tables"),
    )
    index = 1
    while index <= length(args)
        if args[index] in ("--config", "--checkpoint-dir", "--results-dir", "--generated-dir")
            index < length(args) || error("missing value after $(args[index])")
            options[replace(args[index], "--" => "", "-" => "_")] =
                args[index + 1]
            index += 2
        else
            error("unknown argument: $(args[index])")
        end
    end
    return options
end

function load_calibration(config, checkpoint_dir, results_dir)
    critical = read_compatible_checkpoint(
        critical_checkpoint_path(checkpoint_dir), config, "critical_value", 0
    )
    critical === nothing && error("missing pilot critical-value checkpoint")
    validate_critical_payload(config, critical)
    q = Float64(critical["critical_value"])
    confirmation = read_compatible_checkpoint(
        confirmation_checkpoint_path(checkpoint_dir),
        config,
        "unsafe_confirmation",
        0,
    )
    confirmation === nothing && error("missing unsafe-confirmation checkpoint")
    validate_confirmation_payload(config, confirmation, q)
    Bool(confirmation["slightly_unsafe_confirmed"]) ||
        error("the frozen q was not confirmed slightly unsafe")

    locked_path = joinpath(results_dir, "locked_q_manifest.toml")
    isfile(locked_path) || error("missing locked-q manifest")
    locked = TOML.parsefile(locked_path)
    valid = (
        locked["config_signature"] == config_signature(config) &&
        locked["source_signature"] == source_signature() &&
        isapprox(Float64(locked["critical_value"]), q; atol = 1e-15, rtol = 0) &&
        locked["critical_checkpoint_hash"] ==
            file_hash(critical_checkpoint_path(checkpoint_dir)) &&
        locked["frozen_manifest_hash"] ==
            file_hash(joinpath(results_dir, "frozen_manifest.toml"))
    )
    valid || error("locked-q manifest is incompatible")
    return critical, confirmation
end

function collect_certificates(config, checkpoint_dir, q)
    settings = config["certification"]
    expected = Int(settings["repetitions"])
    n_trials = Int(settings["trials_per_point"])
    locations = certification_locations(config)
    n_points = length(locations)
    delta = Float64(settings["lipschitz_delta"])
    per_point_delta = per_point_tail(config)
    lipschitz = sqrt(Int(config["design"]["Tsize"])) /
        Float64(config["design"]["true_sigma"])
    rows = Dict{String,Any}[]
    missing = Int[]

    for repetition in 1:expected
        payload = read_compatible_checkpoint(
            certificate_checkpoint_path(repetition, checkpoint_dir),
            config,
            "certificate",
            repetition,
        )
        if payload === nothing
            push!(missing, repetition)
            continue
        end
        counts = Int.(payload["exceedance_counts"])
        stored_uppers = Float64.(payload["cp_upper_bounds"])
        valid_metadata = (
            isapprox(Float64(payload["critical_value"]), q; atol = 1e-15, rtol = 0) &&
            Int(payload["n_points"]) == n_points &&
            Int(payload["trials_per_point"]) == n_trials &&
            isapprox(Float64(payload["lipschitz_delta"]), delta; atol = 1e-15, rtol = 0) &&
            isapprox(Float64(payload["per_point_delta"]), per_point_delta; atol = 1e-15, rtol = 0) &&
            isapprox(Float64(payload["lipschitz_constant"]), lipschitz; atol = 1e-12, rtol = 0) &&
            Int(payload["seed"]) == deterministic_seed(config, :certificate, repetition) &&
            Int(payload["seed_block_start"]) == Int(settings["seed_block_start"]) &&
            Int(payload["seed_spacing"]) == SEED_SPACING_LOCAL &&
            Float64(payload["runtime_seconds"]) >= 0
        )
        valid_metadata || error("certificate metadata mismatch in repetition $repetition")
        length(counts) == n_points == length(stored_uppers) ||
            error("certificate length mismatch in repetition $repetition")
        all(count -> 0 <= count <= n_trials, counts) ||
            error("invalid count in repetition $repetition")
        uppers = [cp_bounds(count, n_trials, per_point_delta)[2] for count in counts]
        all(isapprox.(uppers, stored_uppers; atol = 1e-12, rtol = 0)) ||
            error("CP reconstruction mismatch in repetition $repetition")
        probit_uppers = [
            upper >= 1 ? Inf : quantile(Normal(), upper) for upper in uppers
        ]
        hull = lowerq_probit_sawtooth_max(locations, probit_uppers, lipschitz)
        certificate = isinf(hull) ? 1.0 : cdf(Normal(), hull)
        isapprox(Float64(payload["CERT"]), certificate; atol = 1e-12, rtol = 0) ||
            error("CERT reconstruction mismatch in repetition $repetition")
        passed = Bool(payload["cert_pass"])
        passed == (certificate <= Float64(config["design"]["alpha_target"])) ||
            error("pass mismatch in repetition $repetition")
        push!(rows, Dict(
            "repetition" => repetition,
            "critical_value" => q,
            "CERT" => certificate,
            "cert_pass" => passed,
            "confirmed_false_certification" => passed,
            "max_node_rate" => maximum(counts) / n_trials,
            "runtime_seconds" => Float64(payload["runtime_seconds"]),
            "seed" => Int(payload["seed"]),
        ))
    end
    if !isempty(missing)
        preview = join(missing[1:min(10, length(missing))], ", ")
        error("missing $(length(missing)) of $expected repetitions ($preview)")
    end
    isempty(rows) && error("no certificate checkpoints found")
    return sort(rows; by = row -> Int(row["repetition"]))
end

function exact_binomial_summary(x, n)
    lower, upper = cp_bounds(x, n, 0.025)
    one_sided_upper = cp_bounds(x, n, 0.05)[2]
    return lower, upper, one_sided_upper
end

function build_summary(config, rows, critical, confirmation)
    n = length(rows)
    x = count(row -> Bool(row["confirmed_false_certification"]), rows)
    rate = x / n
    exact_lower, exact_upper, one_sided_upper = exact_binomial_summary(x, n)
    certificates = Float64[row["CERT"] for row in rows]
    runtimes = Float64[row["runtime_seconds"] for row in rows]
    delta = Float64(config["certification"]["lipschitz_delta"])
    return Dict(
        "repetitions_observed" => n,
        "repetitions_planned" => Int(config["certification"]["repetitions"]),
        "confirmed_false_certifications" => x,
        "false_certification_rate" => rate,
        "exact_95_lower" => exact_lower,
        "exact_95_upper" => exact_upper,
        "one_sided_95_upper" => one_sided_upper,
        "observed_mcse" => sqrt(rate * (1 - rate) / n),
        "mcse_at_nominal_delta" => sqrt(delta * (1 - delta) / n),
        "certificate_pass_rate" => mean(Bool[row["cert_pass"] for row in rows]),
        "mean_CERT" => mean(certificates),
        "sd_CERT" => n > 1 ? std(certificates) : NaN,
        "median_CERT" => median(certificates),
        "mean_runtime_seconds" => mean(runtimes),
        "critical_value" => Float64(critical["critical_value"]),
        "parent_critical_value" =>
            Float64(config["pilot_source"]["reference_critical_value"]),
        "parent_critical_value_logodds" => reference_logodds(config),
        "tail_rule" => config["certification"]["tail_rule"],
        "per_point_tail" => per_point_tail(config),
        "n_points" => Int(config["certification"]["n_points"]),
        "trials_per_point" => Int(config["certification"]["trials_per_point"]),
        "pilot_location" => Float64(critical["selected_location"]),
        "pilot_target_rate" => Float64(critical["target_rejection_rate"]),
        "pilot_trials" => Int(critical["trials"]),
        "confirmation_trials" => Int(confirmation["trials"]),
        "confirmation_rate" => Float64(confirmation["rejection_rate"]),
        "confirmation_one_sided_99_lower" =>
            Float64(confirmation["one_sided_cp_lower"]),
        "confirmation_one_sided_99_upper" =>
            Float64(confirmation["one_sided_cp_upper"]),
        "alpha_target" => Float64(config["design"]["alpha_target"]),
        "upper_guardrail" => Float64(config["confirmation"]["upper_guardrail"]),
        "lipschitz_delta" => delta,
    )
end

function write_outputs(results_dir, generated_dir, rows, summary)
    atomic_write_csv(
        joinpath(results_dir, "certifications.csv"),
        [
            "repetition", "critical_value", "CERT", "cert_pass",
            "confirmed_false_certification", "max_node_rate",
            "runtime_seconds", "seed",
        ],
        rows,
    )
    header = sort(collect(keys(summary)))
    atomic_write_csv(joinpath(results_dir, "summary.csv"), header, [summary])
    table = """
\\begin{tabular}{lr}
\\toprule
Quantity & Estimate \\\\
\\midrule
Fixed critical value & $(@sprintf("%.6f", summary["critical_value"])) \\\\
Confirmation rate & $(@sprintf("%.4f", summary["confirmation_rate"])) \\\\
Confirmation 99\\% CP bounds & [$(@sprintf("%.4f", summary["confirmation_one_sided_99_lower"])), $(@sprintf("%.4f", summary["confirmation_one_sided_99_upper"]))] \\\\
Certificate repetitions & $(summary["repetitions_observed"]) \\\\
Confirmed false certifications & $(summary["confirmed_false_certifications"]) \\\\
False-certification rate & $(@sprintf("%.4f", summary["false_certification_rate"])) \\\\
One-sided 95\\% exact upper bound & $(@sprintf("%.4f", summary["one_sided_95_upper"])) \\\\
Mean CERT (SD) & $(@sprintf("%.4f", summary["mean_CERT"])) ($(@sprintf("%.4f", summary["sd_CERT"]))) \\\\
\\bottomrule
\\end{tabular}
"""
    text = """
The location \\(\\mu^*=$(@sprintf("%.3f", summary["pilot_location"]))\\) was fixed
from the preceding exploratory study. Using $(summary["pilot_trials"]) new
pilot trials at this location, the critical value was set to
$(@sprintf("%.6f", summary["critical_value"])) by targeting a rejection
probability of $(@sprintf("%.3f", summary["pilot_target_rate"])). In the single
pre-specified independent confirmation sample of
$(summary["confirmation_trials"]) trials, the estimated rejection probability
was $(@sprintf("%.4f", summary["confirmation_rate"])). Its one-sided 99\\%
Clopper-Pearson lower and upper bounds were
$(@sprintf("%.4f", summary["confirmation_one_sided_99_lower"])) and
$(@sprintf("%.4f", summary["confirmation_one_sided_99_upper"])), respectively.
Thus the critical value was confirmed to be unsafe at this point but below the
pre-specified 0.030 upper guardrail. Across
$(summary["repetitions_observed"]) independent repetitions of the full
certificate, $(summary["confirmed_false_certifications"]) false certifications
were observed (rate $(@sprintf("%.4f", summary["false_certification_rate"])),
one-sided 95\\% exact upper bound
$(@sprintf("%.4f", summary["one_sided_95_upper"]))). This is a pointwise,
conditional finite-simulation diagnostic for one fixed critical value and does
not establish that the global type I error maximum is below 0.030.
"""
    atomic_write_text(joinpath(generated_dir, "delta_calibration_table.tex"), table)
    atomic_write_text(joinpath(generated_dir, "delta_calibration_text.tex"), text)
end

function main()
    options = parse_arguments(ARGS)
    config = load_config(String(options["config"]))
    checkpoint_dir = abspath(String(options["checkpoint_dir"]))
    results_dir = abspath(String(options["results_dir"]))
    generated_dir = abspath(String(options["generated_dir"]))
    critical, confirmation = load_calibration(
        config, checkpoint_dir, results_dir
    )
    rows = collect_certificates(
        config,
        checkpoint_dir,
        Float64(critical["critical_value"]),
    )
    summary = build_summary(config, rows, critical, confirmation)
    write_outputs(results_dir, generated_dir, rows, summary)
    for key in sort(collect(keys(summary)))
        println(rpad(key, 42), summary[key])
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
