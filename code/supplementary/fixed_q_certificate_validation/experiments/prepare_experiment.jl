#!/usr/bin/env julia

const STUDY_DIR = normpath(joinpath(@__DIR__, ".."))
include(joinpath(STUDY_DIR, "functions", "workflow.jl"))
using .LowerQWorkflow

function main()
    config = load_config()
    checkpoint_dir = CHECKPOINT_DIR
    results_dir = dirname(checkpoint_dir)
    ensure_frozen_manifest(
        joinpath(results_dir, "frozen_manifest.toml"),
        config;
        checkpoint_dir = checkpoint_dir,
    )
    rows = Dict{String,Any}[
        Dict(
            "kind" => "pilot",
            "index" => 0,
            "location" => config["critical_value"]["selected_location"],
            "trials" => config["critical_value"]["trials"],
            "seed" => deterministic_seed(config, :pilot),
            "seed_block" => config["critical_value"]["seed_block"],
        ),
        Dict(
            "kind" => "confirmation",
            "index" => 0,
            "location" => config["critical_value"]["selected_location"],
            "trials" => config["confirmation"]["trials"],
            "seed" => deterministic_seed(config, :confirmation),
            "seed_block" => config["confirmation"]["seed_block"],
        ),
    ]
    for repetition in 1:Int(config["certification"]["repetitions"])
        push!(rows, Dict(
            "kind" => "certificate",
            "index" => repetition,
            "location" => "$(config["certification"]["n_points"])-point frozen grid",
            "trials" => config["certification"]["trials_per_point"],
            "seed" => deterministic_seed(config, :certificate, repetition),
            "seed_block" => "5000 + one_based_location_index",
        ))
    end
    atomic_write_csv(
        joinpath(results_dir, "task_manifest.csv"),
        ["kind", "index", "location", "trials", "seed", "seed_block"],
        rows,
    )
    println("Frozen pilot, one-shot confirmation, and ",
            config["certification"]["repetitions"], " certificates")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
