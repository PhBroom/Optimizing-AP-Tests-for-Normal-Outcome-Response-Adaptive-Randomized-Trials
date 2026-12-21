#!/usr/bin/env python3
"""Pointwise (k = 0) randomization-test Hyperopt over the control-arm ESS column.

This is the k = 0 companion to ``experiments/hyperopt_grid_randomization_test.py``. The production
grid varies k in {0.1, ..., 1.0}. Here k is fixed at 0, so the scenario set
collapses to the single assumed center u = 0 (``ks = []`` in the Julia backend)
and the reported power and p* refer to that center alone.

The randomization test is exact by construction, so, as in the production RT
pipeline, there is no certificate and alpha stays a diagnostic quantity. Everything else follows the production pipeline unchanged: the same
Hyperopt/TPE search over (mu_prior_tuned, N_init_raw, tp) with the same bounds,
``max_evals``, ``search_trials``, ``randomizations``, penalty weight, the
unbuffered feasibility rule (``min_power >= power_target``), the same disjoint RT
seed protocol with a separate verification phase block, and the same diagnostic
power flag ``p_hat >= power_target - 1.96 * MCSE``.

Cells: k = 0 x prior_ess_2 from the production grid (2..10 -> 9 cells), with
cell ids offset by ``K0_CELL_ID_BASE`` so that every seed stream stays disjoint
from the production cells 1..90. The ids match those of
``hyperopt_k0_ap.py`` so that AP and RT k = 0 rows join on
(cell_id, k, prior_ess_2) just like the grid results. Results are written to
their own CSV files and checkpoint directory for later merging into the analysis
scripts. Nothing here touches the existing grid results.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from hyperopt import STATUS_FAIL, STATUS_OK, Trials, fmin, hp, tpe
from hyperopt.exceptions import AllTrialsFailed

# workflow_common lives in Optimization/functions/, one level up from this
# experiments/ folder. It is made importable from wherever the driver is run.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "functions"))

from workflow_common import (
    evaluation_record,
    write_result_tables,
    N_INIT_SEARCH_PROTOCOL,
    n_init_space,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    RANDOMIZATION_TEST_SOURCES,
    atomic_write_json,
    file_sha256,
    fingerprint,
    load_checkpoint,
    load_config,
    min_scenario_wald_lower,
    power_is_admissible,
    power_tolerance_threshold,
    RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE,
    RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE,
    RANDOMIZATION_TEST_SEED_PROTOCOL,
    RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
    randomization_test_search_seed,
    randomization_test_verification_seed,
    run_process_groups,
    runtime_metadata,
    seed_for,
    source_hashes,
    timestamp,
    validate_checkpoint_cell,
    validate_config,
    wald_lower,
)


BASE = Path(__file__).resolve().parents[1]
FUNCTIONS_DIR = BASE / "functions"
RANDOMIZATION_TEST_BACKEND = FUNCTIONS_DIR / "simulate_setup_randomization_test_opt_robust.jl"
RANDOMIZATION_TEST_K0_CHECKPOINTS = CHECKPOINT_DIR / "randomization_test_k0"
RANDOMIZATION_TEST_SEARCH_PROTOCOL = "point_estimate_unbuffered_disjoint_seeds_v2"
SEED_STUDY = "randomization_test_k0"

# k = 0: single assumed center, no robustness interval.
K0_VALUE = 0.0
K0_PROTOCOL = "pointwise_k0_single_center_v1"
# k = 0 cells are numbered 101..109 (the seed streams are separated by study;
# cell ids must stay within 1..SEED_MAX_UNIT of workflow_common).
K0_CELL_ID_BASE = 100

LIST_COLUMNS = (
    "screen_scenario_powers",
    "screen_scenario_alphas",
    "screen_scenario_centers",
    "screen_scenario_ens",
    "final_scenario_powers",
    "final_scenario_alphas",
    "final_scenario_centers",
    "final_scenario_ens",
)


def _parse_ints(value: str | None) -> list[int] | None:
    return None if value is None else [int(x) for x in value.split(",") if x.strip()]


def _k0_cells(
    config: dict[str, Any], ess2: list[int] | None = None
) -> list[tuple[int, float, int]]:
    """Cells of the k = 0 column: one cell per prior_ess_2 of the production grid."""
    full_ess = [int(x) for x in config["grid"]["prior_ess_2"]]
    chosen = full_ess if ess2 is None else [int(x) for x in ess2]
    unknown = [x for x in chosen if x not in full_ess]
    if unknown:
        raise ValueError(f"requested prior_ess_2 outside the production grid: {unknown}")
    return [
        (K0_CELL_ID_BASE + full_ess.index(e) + 1, K0_VALUE, int(e)) for e in chosen
    ]


def _space(config: dict[str, Any]) -> dict[str, Any]:
    bounds = config["design"]["bounds"]
    return {
        "mu_prior_tuned": hp.uniform("mu_prior_tuned", *bounds["mu_prior_tuned"]),
        "N_init_raw": n_init_space(hp, bounds),
        "tp": hp.uniform("tp", *bounds["tp"]),
    }


def _checkpoint_path(cell_id: int, directory: str | Path = RANDOMIZATION_TEST_K0_CHECKPOINTS) -> Path:
    return Path(directory) / f"cell_{cell_id:03d}.json"


def _set_worker_environment(workers: int) -> None:
    os.environ["JULIA_NUM_WORKERS"] = str(int(workers))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


def _optimization_signature(
    config: dict[str, Any],
    max_evals: int,
    search_trials: int,
    randomizations: int,
) -> str:
    return fingerprint(
        {
            "schema": config["schema_version"],
            "design": config["design"],
            "max_evals": int(max_evals),
            "search_trials": int(search_trials),
            "randomizations": int(randomizations),
            "wald_z": float(config["randomization_test"]["wald_z"]),
            "k": K0_VALUE,
            "k0_protocol": K0_PROTOCOL,
            "search_protocol": RANDOMIZATION_TEST_SEARCH_PROTOCOL,
            "seed_protocol": RANDOMIZATION_TEST_SEED_PROTOCOL,
            "search_eval_seed_stride": RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE,
            "search_unit_seed_stride": RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE,
            "verification_phase_offset": RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
            "cell_id_base": int(K0_CELL_ID_BASE),
            "alpha_constraint": None,
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "n_init_search": N_INIT_SEARCH_PROTOCOL,
            "sources": source_hashes(RANDOMIZATION_TEST_SOURCES),
        }
    )


def _verification_signature(
    config: dict[str, Any], optimization_signature: str, verification_trials: int
) -> str:
    return fingerprint(
        {
            "schema": config["schema_version"],
            "optimization_signature": optimization_signature,
            "verification_trials": int(verification_trials),
            "randomizations": int(config["randomization_test"]["randomizations"]),
            "wald_z": float(config["randomization_test"]["wald_z"]),
            "k0_protocol": K0_PROTOCOL,
            "seed_protocol": RANDOMIZATION_TEST_SEED_PROTOCOL,
            "verification_phase_offset": RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "sources": source_hashes(RANDOMIZATION_TEST_SOURCES),
        }
    )


def _base_row(
    config: dict[str, Any],
    cell_id: int,
    ess_2: int,
    max_evals: int,
    search_trials: int,
    randomizations: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    return {
        "schema_version": config["schema_version"],
        "test_type": "randomization_test",
        "cell_id": int(cell_id),
        "k": float(K0_VALUE),
        "prior_ess_1": int(design["prior_ess_1"]),
        "prior_ess_2": int(ess_2),
        "Tsize": int(design["Tsize"]),
        "run_in": int(design["run_in"]),
        "true_sigma": float(design["true_sigma"]),
        "true_gap": float(design["true_gap"]),
        "treatment_prior_shift": float(design["treatment_prior_shift"]),
        "power_target": float(design["power_target"]),
        "wald_z": float(config["randomization_test"]["wald_z"]),
        "k0_protocol": K0_PROTOCOL,
        "n_scenarios": 1,
        "search_protocol": RANDOMIZATION_TEST_SEARCH_PROTOCOL,
        "seed_protocol": RANDOMIZATION_TEST_SEED_PROTOCOL,
        "search_eval_seed_stride": RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE,
        "search_unit_seed_stride": RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE,
        "verification_phase_offset": RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
        "alpha_is_diagnostic_only": True,
        "alpha_constraint": None,
        "max_evals": int(max_evals),
        "hyperopt_seed": seed_for(config, "hyperopt", SEED_STUDY, cell_id),
        "search_trials": int(search_trials),
        "n_randomizations": int(randomizations),
        "optimization_signature": signature,
        "optimization_complete": True,
        "screen_feasible": False,
        "verification_complete": False,
        "final_admissible": False,
        "best_mu_prior_tuned": None,
        "best_N_init": None,
        "best_tp": None,
        "search_seed": None,
        "screen_avg_ens": None,
        "screen_min_power": None,
        "screen_power_lcb": None,
        "screen_max_alpha_diagnostic": None,
        "screen_scenario_powers": None,
        "screen_scenario_alphas": None,
        "screen_scenario_centers": None,
        "screen_scenario_ens": None,
        "final_avg_ens": None,
        "final_p_star": None,
        "final_min_power": None,
        "final_power_lcb": None,
        "final_power_mcse_margin": None,
        "final_power_threshold": None,
        "power_admissibility_rule": "power_gte_target_minus_1.96_mcse",
        "final_max_alpha_diagnostic": None,
        "final_scenario_powers": None,
        "final_scenario_alphas": None,
        "final_scenario_centers": None,
        "final_scenario_ens": None,
    }


def _optimize_cell(
    jl: Any,
    config: dict[str, Any],
    cell_id: int,
    ess_2: int,
    max_evals: int,
    search_trials: int,
    randomizations: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    target = float(design["power_target"])
    z = float(config["randomization_test"]["wald_z"])
    penalty_weight = float(design["penalty_weight"])
    trials = Trials()
    evaluations: list[dict[str, Any]] = []  # every Hyperopt evaluation, in order
    best_feasible: dict[str, float | int] | None = None
    best_infeasible: dict[str, float | int] | None = None
    eval_counter = 0
    failed_evals = 0
    # Empty ks: the scenario set is the assumed center 0 alone (k = 0).
    ks_array = np.zeros(0, dtype=np.float64)

    def objective(point: dict[str, float]) -> dict[str, Any]:
        nonlocal eval_counter, failed_evals, best_feasible, best_infeasible
        eval_counter += 1
        seed = randomization_test_search_seed(config, SEED_STUDY, cell_id, eval_counter)
        candidate = {
            "mu": float(point["mu_prior_tuned"]),
            "N_raw": float(point["N_init_raw"]),
            "tp": float(point["tp"]),
            "seed": int(seed),
        }
        try:
            # Search: HA only (the RT is exact, alpha is checked for the
            # selected design in the breakdown and the verification).
            avg_ens, min_power, _ = jl.simulate_stats_robust_randomization_test(
                [candidate["mu"], candidate["N_raw"], candidate["tp"]],
                seed=int(seed),
                ks=ks_array,
                prior_ess_1=int(design["prior_ess_1"]),
                prior_ess_2=int(ess_2),
                treatment_prior_shift=float(design["treatment_prior_shift"]),
                power_method="min",
                alpha_method="max",
                Tsize=int(design["Tsize"]),
                run_in=int(design["run_in"]),
                n_randomizations=int(randomizations),
                num_trials=int(search_trials),
                include_h0=False,
            )
            candidate.update(
                {
                    "avg_ens": float(avg_ens),
                    "min_power": float(min_power),
                    "power_lcb": wald_lower(float(min_power), search_trials, z),
                }
            )
        except Exception:
            failed_evals += 1
            evaluations.append({**evaluation_record(eval_counter, candidate), "loss": None, "status": "fail"})
            return {"status": STATUS_FAIL}

        feasible = float(candidate["min_power"]) >= target
        if feasible:
            if best_feasible is None or float(candidate["avg_ens"]) > float(
                best_feasible["avg_ens"]
            ):
                best_feasible = candidate
        elif best_infeasible is None or (
            float(candidate["min_power"]),
            float(candidate["avg_ens"]),
        ) > (
            float(best_infeasible["min_power"]),
            float(best_infeasible["avg_ens"]),
        ):
            best_infeasible = candidate
        loss = -float(candidate["avg_ens"]) + penalty_weight * max(
            0.0, target - float(candidate["min_power"])
        )
        evaluations.append({**evaluation_record(eval_counter, candidate), "loss": loss, "status": "ok"})
        return {"loss": loss, "status": STATUS_OK}

    start = time.time()
    try:
        fmin(
            fn=objective,
            space=_space(config),
            algo=tpe.suggest,
            max_evals=int(max_evals),
            trials=trials,
            rstate=np.random.default_rng(seed_for(config, "hyperopt", SEED_STUDY, cell_id)),
            show_progressbar=False,
        )
    except AllTrialsFailed:
        pass

    row = _base_row(
        config,
        cell_id,
        ess_2,
        max_evals,
        search_trials,
        randomizations,
        signature,
    )
    row.update(
        {
            "optimization_runtime_seconds": time.time() - start,
            "actual_evals": len(trials.trials),
            "search_evaluations": evaluations,
            "failed_evals": int(failed_evals),
            "diagnostic_best_infeasible_mu": None
            if best_infeasible is None
            else best_infeasible["mu"],
            "diagnostic_best_infeasible_N_init": None
            if best_infeasible is None
            else int(2 * round(float(best_infeasible["N_raw"]) / 2.0)),
            "diagnostic_best_infeasible_tp": None
            if best_infeasible is None
            else best_infeasible["tp"],
            "diagnostic_best_infeasible_power": None
            if best_infeasible is None
            else best_infeasible["min_power"],
            "diagnostic_best_infeasible_power_lcb": None
            if best_infeasible is None
            else best_infeasible["power_lcb"],
            "diagnostic_best_infeasible_avg_ens": None
            if best_infeasible is None
            else best_infeasible["avg_ens"],
        }
    )
    if best_feasible is None:
        row["pipeline_status"] = "no_screen_feasible_candidate"
        return row

    n_init = int(2 * round(float(best_feasible["N_raw"]) / 2.0))
    try:
        (
            avg_ens,
            min_power,
            max_alpha,
            powers,
            alphas,
            centers,
            ens_values,
        ) = jl.compute_scenario_breakdown_randomization_test(
            [best_feasible["mu"], float(n_init), best_feasible["tp"]],
            seed=int(best_feasible["seed"]),
            ks=ks_array,
            prior_ess_1=int(design["prior_ess_1"]),
            prior_ess_2=int(ess_2),
            treatment_prior_shift=float(design["treatment_prior_shift"]),
            power_method="min",
            alpha_method="max",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            n_randomizations=int(randomizations),
            num_trials=int(search_trials),
        )
        scenario_centers = [float(x) for x in centers]
        if len(scenario_centers) != 1 or scenario_centers[0] != 0.0:
            raise RuntimeError(
                "k = 0 must yield exactly the assumed center 0, got "
                f"{scenario_centers}"
            )
        scenario_powers = [float(x) for x in powers]
        screen_feasible = float(min_power) >= target
        row.update(
            {
                "best_mu_prior_tuned": float(best_feasible["mu"]),
                "best_N_init": n_init,
                "best_tp": float(best_feasible["tp"]),
                "search_seed": int(best_feasible["seed"]),
                "screen_avg_ens": float(avg_ens),
                "screen_min_power": float(min_power),
                "screen_power_lcb": float(
                    min_scenario_wald_lower(scenario_powers, search_trials, z)
                ),
                "screen_max_alpha_diagnostic": float(max_alpha),
                "screen_scenario_powers": scenario_powers,
                "screen_scenario_alphas": [float(x) for x in alphas],
                "screen_scenario_centers": scenario_centers,
                "screen_scenario_ens": [float(x) for x in ens_values],
                "screen_feasible": bool(screen_feasible),
                "pipeline_status": "optimized_feasible"
                if screen_feasible
                else "screen_breakdown_infeasible",
            }
        )
    except Exception as exc:
        row.update(
            {
                "pipeline_status": "screen_breakdown_error",
                "pipeline_error": f"{type(exc).__name__}: {exc}",
            }
        )
    return row


def _optimization_worker(
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    workers: int,
    checkpoint_dir: str,
    result_queue: Any,
) -> None:
    _set_worker_environment(workers)
    from juliacall import Main as jl

    jl.include(str(RANDOMIZATION_TEST_BACKEND))
    for task in tasks:
        row = _optimize_cell(jl=jl, config=config, **task)
        atomic_write_json(_checkpoint_path(int(row["cell_id"]), checkpoint_dir), row)
        result_queue.put(row)


def _verify_cell(
    jl: Any,
    config: dict[str, Any],
    row: dict[str, Any],
    signature: str,
    verification_trials: int,
) -> dict[str, Any]:
    result = dict(row)
    result["verification_signature"] = signature
    result["verification_trials"] = int(verification_trials)
    result["verification_complete"] = False
    if not result.get("screen_feasible"):
        result.update(
            {
                "verification_complete": True,
                "verification_skipped": True,
                "final_admissible": False,
                "pipeline_status": "not_verified_no_screen_feasible_candidate",
            }
        )
        return result

    design = config["design"]
    randomization_test = config["randomization_test"]
    seed = randomization_test_verification_seed(config, SEED_STUDY, int(result["cell_id"]))
    ks_array = np.zeros(0, dtype=np.float64)
    start = time.time()
    try:
        (
            avg_ens,
            min_power,
            max_alpha,
            powers,
            alphas,
            centers,
            ens_values,
        ) = jl.compute_scenario_breakdown_randomization_test(
            [
                float(result["best_mu_prior_tuned"]),
                float(result["best_N_init"]),
                float(result["best_tp"]),
            ],
            seed=int(seed),
            ks=ks_array,
            prior_ess_1=int(design["prior_ess_1"]),
            prior_ess_2=int(result["prior_ess_2"]),
            treatment_prior_shift=float(design["treatment_prior_shift"]),
            power_method="min",
            alpha_method="max",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            n_randomizations=int(randomization_test["randomizations"]),
            num_trials=int(verification_trials),
        )
        scenario_powers = [float(x) for x in powers]
        power_lcb = min_scenario_wald_lower(
            scenario_powers, verification_trials, float(randomization_test["wald_z"])
        )
        power_threshold = power_tolerance_threshold(
            float(min_power), verification_trials, float(design["power_target"]),
            float(randomization_test["wald_z"]),
        )
        final_admissible = power_is_admissible(
            float(min_power), verification_trials, float(design["power_target"]),
            float(randomization_test["wald_z"]),
        )
        result.update(
            {
                "verification_seed": int(seed),
                "verification_complete": True,
                "verification_skipped": False,
                "verification_runtime_seconds": time.time() - start,
                "final_avg_ens": float(avg_ens),
                "final_p_star": float(avg_ens) / float(design["Tsize"]),
                "final_min_power": float(min_power),
                "final_power_lcb": float(power_lcb),
                "final_power_mcse_margin": float(design["power_target"]) - float(power_threshold),
                "final_power_threshold": float(power_threshold),
                "power_admissibility_rule": "power_gte_target_minus_1.96_mcse",
                "final_max_alpha_diagnostic": float(max_alpha),
                "final_scenario_powers": scenario_powers,
                "final_scenario_alphas": [float(x) for x in alphas],
                "final_scenario_centers": [float(x) for x in centers],
                "final_scenario_ens": [float(x) for x in ens_values],
                "final_admissible": bool(final_admissible),
                "pipeline_status": "final_admissible"
                if final_admissible
                else "final_power_failed",
            }
        )
    except Exception as exc:
        result.update(
            {
                "verification_runtime_seconds": time.time() - start,
                "verification_complete": False,
                "final_admissible": False,
                "pipeline_status": "verification_error",
                "pipeline_error": f"{type(exc).__name__}: {exc}",
            }
        )
    return result


def _verification_worker(
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    workers: int,
    verification_trials: int,
    checkpoint_dir: str,
    result_queue: Any,
) -> None:
    _set_worker_environment(workers)
    from juliacall import Main as jl

    jl.include(str(RANDOMIZATION_TEST_BACKEND))
    for row in tasks:
        signature = _verification_signature(
            config, row["optimization_signature"], verification_trials
        )
        result = _verify_cell(jl, config, row, signature, verification_trials)
        atomic_write_json(_checkpoint_path(int(result["cell_id"]), checkpoint_dir), result)
        result_queue.put(result)


def _write_table(
    config: dict[str, Any],
    cells: list[tuple[int, float, int]],
    phase: str,
    out: str | None,
    checkpoint_dir: str | Path,
) -> Path:
    software = runtime_metadata(config)
    software_columns = {
        "software_python_version": software["python_version"],
        "software_julia_version": software["julia_version"],
        "software_julia_packages": software["julia_packages"],
        "software_platform": software["platform"],
        "software_git_commit": software["git_commit"],
        "software_config_sha256": software["config_sha256"],
        "software_randomization_test_backend_sha256": file_sha256(RANDOMIZATION_TEST_BACKEND),
    }
    rows = []
    for cell_id, _, _ in cells:
        row = load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
        if row is None:
            raise RuntimeError(f"missing RT k=0 checkpoint for cell {cell_id}")
        rows.append(row)
    rows.sort(key=lambda x: int(x["cell_id"]))
    full = len(cells) == len(config["grid"]["prior_ess_2"])
    if out:
        latest = Path(out)
    elif phase == "optimize":
        latest = RESULTS_DIR / (
            "randomization_test_k0_candidates.csv" if full else "randomization_test_k0_candidates_subset.csv"
        )
    else:
        latest = RESULTS_DIR / (
            "method_comparison_randomization_test_k0.csv" if full else "method_comparison_randomization_test_k0_subset.csv"
        )
    write_result_tables(latest, rows, "cell_id", LIST_COLUMNS, software_columns)
    return latest


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.max_evals is not None:
        config["design"]["max_evals"] = int(args.max_evals)
    if args.search_trials is not None:
        config["randomization_test"]["search_trials"] = int(args.search_trials)
    if args.verification_trials is not None:
        config["randomization_test"]["verification_trials"] = int(args.verification_trials)
    if args.n_rand is not None:
        config["randomization_test"]["randomizations"] = int(args.n_rand)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("optimize", "verify", "all"), default="all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--ess2", default=None)
    parser.add_argument("--max-evals", type=int, default=None)
    parser.add_argument("--search-trials", type=int, default=None)
    parser.add_argument("--verification-trials", type=int, default=None)
    parser.add_argument("--n-rand", type=int, default=None)
    parser.add_argument("--n-parallel", type=int, default=None)
    parser.add_argument("--julia-workers", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = copy.deepcopy(load_config(args.config))
    _apply_overrides(config, args)
    validate_config(config)
    cells = _k0_cells(config, _parse_ints(args.ess2))
    parallel = config["parallel"]
    n_parallel = int(args.n_parallel or parallel["processes"])
    julia_workers = int(parallel["julia_workers_per_process"] if args.julia_workers is None
                        else args.julia_workers)
    max_evals = int(config["design"]["max_evals"])
    search_trials = int(config["randomization_test"]["search_trials"])
    verification_trials = int(config["randomization_test"]["verification_trials"])
    randomizations = int(config["randomization_test"]["randomizations"])
    checkpoint_dir = Path(args.checkpoint_dir or RANDOMIZATION_TEST_K0_CHECKPOINTS)
    optimization_signature = _optimization_signature(
        config, max_evals, search_trials, randomizations
    )

    if args.phase in ("optimize", "all"):
        tasks = []
        for cell_id, _, ess_2 in cells:
            existing = load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
            if existing and not args.force:
                if existing.get("optimization_signature") != optimization_signature:
                    raise RuntimeError(
                        f"cell {cell_id} checkpoint has incompatible optimization settings; "
                        "use --force to replace it"
                    )
                if existing.get("optimization_complete"):
                    continue
            tasks.append(
                {
                    "cell_id": cell_id,
                    "ess_2": ess_2,
                    "max_evals": max_evals,
                    "search_trials": search_trials,
                    "randomizations": randomizations,
                    "signature": optimization_signature,
                }
            )
        run_process_groups(
            _optimization_worker,
            tasks,
            (config, julia_workers, str(checkpoint_dir)),
            n_parallel,
        )

    if args.phase in ("verify", "all"):
        tasks = []
        for cell_id, k, ess_2 in cells:
            row = load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
            if row is None or not row.get("optimization_complete"):
                raise RuntimeError(f"cell {cell_id} has no completed RT k=0 optimization")
            validate_checkpoint_cell(row, config, cell_id, k, ess_2, "randomization_test")
            if row.get("optimization_signature") != optimization_signature:
                raise RuntimeError(
                    f"cell {cell_id} optimization checkpoint does not match the "
                    "current RT k=0 search protocol; rerun the optimization phase"
                )
            signature = _verification_signature(
                config, row["optimization_signature"], verification_trials
            )
            if row.get("verification_signature") not in (None, signature):
                raise RuntimeError(
                    f"cell {cell_id} checkpoint has incompatible verification settings; "
                    "start a new prespecified run rather than changing the end check"
                )
            if row.get("verification_complete") and not args.force:
                continue
            if not row.get("screen_feasible"):
                row = _verify_cell(None, config, row, signature, verification_trials)
                atomic_write_json(_checkpoint_path(cell_id, checkpoint_dir), row)
            else:
                tasks.append(row)
        run_process_groups(
            _verification_worker,
            tasks,
            (config, julia_workers, verification_trials, str(checkpoint_dir)),
            n_parallel,
        )

    latest = _write_table(config, cells, args.phase, args.out, checkpoint_dir)
    metadata = runtime_metadata(config)
    metadata.update(
        {
            "phase": args.phase,
            "k": K0_VALUE,
            "k0_protocol": K0_PROTOCOL,
            "verification_trials": verification_trials,
            "cells": [cell_id for cell_id, _, _ in cells],
            "output": str(latest.resolve()),
            "randomization_test_backend_sha256": file_sha256(RANDOMIZATION_TEST_BACKEND),
        }
    )
    metadata_dir = Path(args.out).resolve().parent if args.out else RESULTS_DIR
    atomic_write_json(metadata_dir / f"randomization_test_k0_run_metadata_{timestamp()}.json", metadata)
    rows = [
        load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
        for cell_id, _, _ in cells
    ]
    errors = [row for row in rows if row and str(row.get("pipeline_status", "")).endswith("_error")]
    print(f"RT k=0 phase={args.phase} complete: {len(rows)} cells -> {latest}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} RT k=0 cells ended with pipeline errors")


if __name__ == "__main__":
    main()
