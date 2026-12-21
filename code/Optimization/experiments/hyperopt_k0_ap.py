#!/usr/bin/env python3
"""Pointwise (k = 0) AP Hyperopt over the control-arm ESS column, without certificate.

This is the k = 0 companion to ``experiments/hyperopt_grid_ap.py``. The production
grid varies k in {0.1, ..., 1.0}. Here k is fixed at 0, so the robustness
interval [-k*sigma, +k*sigma] collapses to the single assumed center u = 0 and
the scenario set reduces to that one center (``ks = []`` in the Julia backend,
exactly as in ``supplementary/pointwise_ap_optimizer_comparison``).

Consequences of k = 0, and why there is no certificate here:

* Without misspecification the AP critical value is recalibrated as the
  empirical (1 - alpha_target) quantile of the H0 statistic on fresh null
  trials at the very center that is simulated, so its type I error equals the
  target only up to the Monte Carlo error of that quantile (no finite-sample
  guarantee). There is no sup over an interval to bound, hence no Lipschitz
  mesh, no Clopper-Pearson envelope, and no staged certificate.
* Therefore no alpha planning shrinkage is applied: the search and the
  verification both run at ``alpha_level = ap.alpha_target``, not at the
  ``alpha_plan`` of the certified pipeline. Nothing in this script touches
  ``family_size``, ``delta_global``, or any of the certified grid results.

Everything else follows the production pipeline unchanged: the same Hyperopt/TPE
search over (mu_prior_tuned, N_init_raw, tp) with the same bounds, ``max_evals``,
``screen_trials``, penalty weight, unbuffered feasibility rule
(``min_power >= power_target``), the same disjoint AP search seed protocol, the
same diagnostic two-sample bootstrap MCSE, and the same diagnostic power flag
``p_hat >= power_target - 1.96 * MCSE`` on a fresh verification sample.

Phase 2 ("verify") replaces the certificate: the selected design is re-simulated
once with fresh, disjoint seeds and ``--verification-trials`` trials (default:
the certificate's ``trials_per_point``, so the final power of a k = 0 cell has
the same Monte Carlo precision as the final power of a certified grid cell).

Cells: k = 0 x prior_ess_2 from the production grid (2..10 -> 9 cells), with
cell ids offset by ``K0_CELL_ID_BASE`` so that every seed stream stays disjoint
from the production cells 1..90. Results are written to their own CSV files and
checkpoint directory for later merging into the analysis scripts.

The certificate columns of the production AP table are intentionally absent:
``certification_required`` is False and ``certified`` is empty, because there is
no certificate to report. ``final_admissible`` is the power diagnostic flag.
Merge with ``dplyr::bind_rows()`` (as ``analyze_method_comparison.R`` already
does), not ``rbind()``.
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
    RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
    AP_SOURCES,
    AP_SEARCH_EVAL_STRIDE,
    AP_SEARCH_SEED_PROTOCOL,
    AP_SEARCH_UNIT_STRIDE,
    ap_search_seed,
    atomic_write_json,
    file_sha256,
    fingerprint,
    load_checkpoint,
    load_config,
    mcse_lower,
    min_scenario_wald_lower,
    power_is_admissible,
    power_tolerance_threshold,
    run_process_groups,
    runtime_metadata,
    SEED_STUDY_STRIDE,
    seed_for,
    seed_study_index,
    seed_unit_index,
    source_hashes,
    timestamp,
    validate_checkpoint_cell,
    validate_config,
)


BASE = Path(__file__).resolve().parents[1]
FUNCTIONS_DIR = BASE / "functions"
AP_BACKEND = FUNCTIONS_DIR / "simulate_setup_ap_opt_robust.jl"
AP_K0_CHECKPOINTS = CHECKPOINT_DIR / "ap_k0"
MCSE_PROTOCOL = "candidate_specific_replicate_keyed_bootstrap_diagnostic_unbuffered_search_v3"
MCSE_BOOTSTRAP_REPLICATES = 2000
SEED_STUDY = "ap_k0"

# k = 0: single assumed center, no robustness interval, no certificate.
K0_VALUE = 0.0
K0_PROTOCOL = "pointwise_k0_single_center_no_certificate_v2"
ALPHA_CONTROL_ARGUMENT = "empirical_null_quantile_recalibration_at_assumed_center"
# k = 0 cells are numbered 101..109 (the seed streams are separated by study,
# cell ids must stay within 1..SEED_MAX_UNIT of workflow_common).
K0_CELL_ID_BASE = 100
# Phase offset separating the verification seeds from the search seed blocks
# (the same phase offset as the RT verification, the study key separates them).
AP_K0_VERIFICATION_PHASE_OFFSET = RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET
K0_SEED_PROTOCOL = "study_keyed_cell_eval_phase_blocks_k0_v2"

LIST_COLUMNS = (
    "screen_scenario_powers",
    "screen_scenario_centers",
    "screen_scenario_ens",
    "final_scenario_powers",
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


def _verification_seed(config: dict[str, Any], cell_id: int) -> int:
    """Verification seed block, disjoint from every search block and study."""
    return (
        int(config["seeds"]["ap_certificate"])
        + AP_K0_VERIFICATION_PHASE_OFFSET
        + seed_study_index(SEED_STUDY) * SEED_STUDY_STRIDE
        + seed_unit_index(cell_id) * AP_SEARCH_UNIT_STRIDE
    )


def _space(config: dict[str, Any]) -> dict[str, Any]:
    bounds = config["design"]["bounds"]
    return {
        "mu_prior_tuned": hp.uniform("mu_prior_tuned", *bounds["mu_prior_tuned"]),
        "N_init_raw": n_init_space(hp, bounds),
        "tp": hp.uniform("tp", *bounds["tp"]),
    }


def _checkpoint_path(cell_id: int, directory: str | Path = AP_K0_CHECKPOINTS) -> Path:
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
    config: dict[str, Any], max_evals: int, screen_trials: int
) -> str:
    return fingerprint(
        {
            "schema": config["schema_version"],
            "design": config["design"],
            "max_evals": int(max_evals),
            "screen_trials": int(screen_trials),
            # No certificate at k = 0: the search runs at the alpha target itself.
            "alpha_level": float(config["ap"]["alpha_target"]),
            "k": K0_VALUE,
            "k0_protocol": K0_PROTOCOL,
            "mcse_protocol": MCSE_PROTOCOL,
            "search_seed_protocol": AP_SEARCH_SEED_PROTOCOL,
            "search_eval_seed_stride": AP_SEARCH_EVAL_STRIDE,
            "search_unit_seed_stride": AP_SEARCH_UNIT_STRIDE,
            "search_seed_base": int(config["seeds"]["search_julia"]),
            "cell_id_base": int(K0_CELL_ID_BASE),
            "mcse_bootstrap_replicates": MCSE_BOOTSTRAP_REPLICATES,
            "wald_z": float(config["ap"]["wald_z"]),
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "n_init_search": N_INIT_SEARCH_PROTOCOL,
            "sources": source_hashes(AP_SOURCES),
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
            "alpha_level": float(config["ap"]["alpha_target"]),
            "wald_z": float(config["ap"]["wald_z"]),
            "k0_protocol": K0_PROTOCOL,
            "verification_phase_offset": AP_K0_VERIFICATION_PHASE_OFFSET,
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "sources": source_hashes(AP_SOURCES),
        }
    )


def _base_row(
    config: dict[str, Any],
    cell_id: int,
    ess_2: int,
    max_evals: int,
    screen_trials: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    ap = config["ap"]
    return {
        "schema_version": config["schema_version"],
        "test_type": "ap",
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
        "alpha_target": float(ap["alpha_target"]),
        # No certificate at k = 0, so the planned alpha equals the target.
        "alpha_plan": float(ap["alpha_target"]),
        "alpha_planning_rule": "no_certificate_alpha_plan_equals_target",
        "k0_protocol": K0_PROTOCOL,
        "certification_required": False,
        "certified": None,
        "alpha_control_argument": ALPHA_CONTROL_ARGUMENT,
        "n_scenarios": 1,
        "mcse_protocol": MCSE_PROTOCOL,
        "search_seed_protocol": AP_SEARCH_SEED_PROTOCOL,
        "seed_protocol": K0_SEED_PROTOCOL,
        "search_eval_seed_stride": AP_SEARCH_EVAL_STRIDE,
        "search_unit_seed_stride": AP_SEARCH_UNIT_STRIDE,
        "verification_phase_offset": AP_K0_VERIFICATION_PHASE_OFFSET,
        "screen_bootstrap_mcse": None,
        "screen_bootstrap_error": None,
        "screen_bootstrap_replicates": MCSE_BOOTSTRAP_REPLICATES,
        "wald_z": float(ap["wald_z"]),
        "hyperopt_seed": seed_for(config, "hyperopt", SEED_STUDY, cell_id),
        # Unbuffered adaptive search threshold, MCSE/LCB are diagnostic only.
        "effective_search_power_threshold": float(design["power_target"]),
        "max_evals": int(max_evals),
        "screen_trials": int(screen_trials),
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
        "screen_crit": None,
        "screen_scenario_powers": None,
        "screen_scenario_centers": None,
        "screen_scenario_ens": None,
        "final_crit": None,
        "final_avg_ens": None,
        "final_p_star": None,
        "final_min_power": None,
        "final_power_lcb": None,
        "final_power_mcse_margin": None,
        "final_power_threshold": None,
        "power_admissibility_rule": "power_gte_target_minus_1.96_mcse",
        "final_scenario_powers": None,
        "final_scenario_centers": None,
        "final_scenario_ens": None,
    }


def _optimize_cell(
    jl: Any,
    config: dict[str, Any],
    cell_id: int,
    ess_2: int,
    max_evals: int,
    screen_trials: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    power_target = float(design["power_target"])
    alpha_level = float(config["ap"]["alpha_target"])
    wald_z = float(config["ap"]["wald_z"])
    penalty_weight = float(design["penalty_weight"])
    trials = Trials()
    evaluations: list[dict[str, Any]] = []  # every Hyperopt evaluation, in order
    best_feasible: dict[str, float | int] | None = None
    best_infeasible: dict[str, float | int] | None = None
    eval_counter = 0
    failed_evals = 0
    # Empty ks: the scenario set is the assumed center 0 alone (k = 0).
    ks_array = np.zeros(0, dtype=np.float64)

    def screen_stats(candidate: dict[str, Any], n_boot: int) -> Any:
        # Search call (n_boot = 0) and, for the selected candidate only, the
        # same call with the bootstrap MCSE: same inputs and seed, so the MCSE
        # equals the one the search used to compute for every candidate.
        return jl.simulate_stats_robust(
            [candidate["mu"], candidate["N_raw"], candidate["tp"]],
            seed=int(candidate["seed"]),
            n_boot=n_boot,
            ks=ks_array,
            prior_ess_1=int(design["prior_ess_1"]),
            prior_ess_2=int(ess_2),
            treatment_prior_shift=float(design["treatment_prior_shift"]),
            crit_method="max",
            power_method="min",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            alpha_level=alpha_level,
            num_trials=int(screen_trials),
        )

    def objective(point: dict[str, float]) -> dict[str, Any]:
        nonlocal eval_counter, failed_evals, best_feasible, best_infeasible
        eval_counter += 1
        seed = ap_search_seed(config, SEED_STUDY, cell_id, eval_counter)
        candidate = {
            "mu": float(point["mu_prior_tuned"]),
            "N_raw": float(point["N_init_raw"]),
            "tp": float(point["tp"]),
            "seed": int(seed),
        }
        try:
            avg_ens, min_power, _ = screen_stats(candidate, 0)
            candidate["avg_ens"] = float(avg_ens)
            candidate["min_power"] = float(min_power)
        except Exception:
            failed_evals += 1
            evaluations.append({**evaluation_record(eval_counter, candidate), "loss": None, "status": "fail"})
            return {"status": STATUS_FAIL}

        feasible = float(candidate["min_power"]) >= power_target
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
            0.0, power_target - float(candidate["min_power"])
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

    row = _base_row(config, cell_id, ess_2, max_evals, screen_trials, signature)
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
            powers,
            centers,
            crit,
            ens_values,
        ) = jl.compute_scenario_breakdown(
            [best_feasible["mu"], float(n_init), best_feasible["tp"]],
            seed=int(best_feasible["seed"]),
            ks=ks_array,
            prior_ess_1=int(design["prior_ess_1"]),
            prior_ess_2=int(ess_2),
            treatment_prior_shift=float(design["treatment_prior_shift"]),
            crit_method="max",
            power_method="min",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            alpha_level=alpha_level,
            num_trials=int(screen_trials),
        )
        scenario_centers = [float(x) for x in centers]
        if len(scenario_centers) != 1 or scenario_centers[0] != 0.0:
            raise RuntimeError(
                "k = 0 must yield exactly the assumed center 0, got "
                f"{scenario_centers}"
            )
        # Diagnostic only: if the bootstrap fails, the error is recorded and the
        # selected design is kept.
        try:
            screen_bootstrap_mcse = float(
                screen_stats(best_feasible, MCSE_BOOTSTRAP_REPLICATES)[2]
            )
            screen_bootstrap_error = None
        except Exception as exc:
            screen_bootstrap_mcse = None
            screen_bootstrap_error = f"{type(exc).__name__}: {exc}"
        screen_feasible = float(min_power) >= power_target
        row.update(
            {
                "best_mu_prior_tuned": float(best_feasible["mu"]),
                "best_N_init": n_init,
                "best_tp": float(best_feasible["tp"]),
                "search_seed": int(best_feasible["seed"]),
                "screen_avg_ens": float(avg_ens),
                "screen_min_power": float(min_power),
                "screen_bootstrap_mcse": screen_bootstrap_mcse,
                "screen_bootstrap_error": screen_bootstrap_error,
                "screen_power_lcb": None if screen_bootstrap_mcse is None
                else float(mcse_lower(float(min_power), screen_bootstrap_mcse, wald_z)),
                "effective_search_power_threshold": power_target,
                "screen_crit": float(crit),
                "screen_scenario_powers": [float(x) for x in powers],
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

    jl.include(str(AP_BACKEND))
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
    """One fresh, independent high-precision repeat of the selected design."""
    result = dict(row)
    result["verification_signature"] = signature
    result["verification_trials"] = int(verification_trials)
    result["verification_complete"] = False
    if not bool(result.get("screen_feasible")):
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
    ap = config["ap"]
    alpha_level = float(ap["alpha_target"])
    wald_z = float(ap["wald_z"])
    power_target = float(design["power_target"])
    seed = _verification_seed(config, int(result["cell_id"]))
    ks_array = np.zeros(0, dtype=np.float64)
    start = time.time()
    try:
        (
            avg_ens,
            min_power,
            powers,
            centers,
            crit,
            ens_values,
        ) = jl.compute_scenario_breakdown(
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
            crit_method="max",
            power_method="min",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            alpha_level=alpha_level,
            num_trials=int(verification_trials),
        )
        scenario_powers = [float(x) for x in powers]
        power_threshold = power_tolerance_threshold(
            float(min_power), int(verification_trials), power_target, wald_z
        )
        final_admissible = power_is_admissible(
            float(min_power), int(verification_trials), power_target, wald_z
        )
        result.update(
            {
                "verification_seed": int(seed),
                "verification_complete": True,
                "verification_skipped": False,
                "verification_runtime_seconds": time.time() - start,
                "final_crit": float(crit),
                "final_avg_ens": float(avg_ens),
                "final_p_star": float(avg_ens) / float(design["Tsize"]),
                "final_min_power": float(min_power),
                "final_power_lcb": float(
                    min_scenario_wald_lower(
                        scenario_powers, int(verification_trials), wald_z
                    )
                ),
                "final_power_mcse_margin": power_target - float(power_threshold),
                "final_power_threshold": float(power_threshold),
                "power_admissibility_rule": "power_gte_target_minus_1.96_mcse",
                "final_scenario_powers": scenario_powers,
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

    jl.include(str(AP_BACKEND))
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
        "software_ap_backend_sha256": file_sha256(AP_BACKEND),
    }
    rows = []
    for cell_id, _, _ in cells:
        row = load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
        if row is None:
            raise RuntimeError(f"missing AP k=0 checkpoint for cell {cell_id}")
        rows.append(row)
    rows.sort(key=lambda x: int(x["cell_id"]))
    full = len(cells) == len(config["grid"]["prior_ess_2"])
    if out:
        latest = Path(out)
    elif phase == "optimize":
        latest = RESULTS_DIR / (
            "ap_k0_candidates.csv" if full else "ap_k0_candidates_subset.csv"
        )
    else:
        latest = RESULTS_DIR / (
            "method_comparison_ap_k0.csv" if full else "method_comparison_ap_k0_subset.csv"
        )
    write_result_tables(latest, rows, "cell_id", LIST_COLUMNS, software_columns)
    return latest


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.max_evals is not None:
        config["design"]["max_evals"] = int(args.max_evals)
    if args.screen_trials is not None:
        config["ap"]["screen_trials"] = int(args.screen_trials)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("optimize", "verify", "all"), default="all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--ess2", default=None)
    parser.add_argument("--max-evals", type=int, default=None)
    parser.add_argument("--screen-trials", type=int, default=None)
    parser.add_argument(
        "--verification-trials",
        type=int,
        default=None,
        help="trials for the fresh final repeat "
        "(default: ap.certificate.trials_per_point, matching the certified cells)",
    )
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
    screen_trials = int(config["ap"]["screen_trials"])
    verification_trials = int(
        args.verification_trials
        if args.verification_trials is not None
        else config["ap"]["certificate"]["trials_per_point"]
    )
    checkpoint_dir = Path(args.checkpoint_dir or AP_K0_CHECKPOINTS)
    optimization_signature = _optimization_signature(config, max_evals, screen_trials)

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
                    "screen_trials": screen_trials,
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
                raise RuntimeError(f"cell {cell_id} has no completed AP k=0 optimization")
            if row.get("mcse_protocol") != MCSE_PROTOCOL:
                raise RuntimeError(
                    f"cell {cell_id} checkpoint uses an incompatible MCSE protocol; "
                    "rerun the optimization phase"
                )
            validate_checkpoint_cell(row, config, cell_id, k, ess_2, "ap")
            if row.get("optimization_signature") != optimization_signature:
                raise RuntimeError(
                    f"cell {cell_id} optimization checkpoint does not match the "
                    "current AP k=0 search protocol; rerun the optimization phase"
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
            "certification_required": False,
            "alpha_level": float(config["ap"]["alpha_target"]),
            "verification_trials": verification_trials,
            "cells": [cell_id for cell_id, _, _ in cells],
            "output": str(latest.resolve()),
            "ap_backend_sha256": file_sha256(AP_BACKEND),
        }
    )
    metadata_dir = Path(args.out).resolve().parent if args.out else RESULTS_DIR
    atomic_write_json(metadata_dir / f"ap_k0_run_metadata_{timestamp()}.json", metadata)
    rows = [
        load_checkpoint(_checkpoint_path(cell_id, checkpoint_dir))
        for cell_id, _, _ in cells
    ]
    errors = [row for row in rows if row and str(row.get("pipeline_status", "")).endswith("_error")]
    print(f"AP k=0 phase={args.phase} complete: {len(rows)} cells -> {latest}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} AP k=0 cells ended with pipeline errors")


if __name__ == "__main__":
    main()
