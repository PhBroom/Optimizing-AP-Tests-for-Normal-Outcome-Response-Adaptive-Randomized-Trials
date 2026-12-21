#!/usr/bin/env python3
"""Lipschitz-certified reliability study for the AP test.

Instead of a ``(k, ess_2)`` grid, one cell is fixed (``k``, default 0.2, control-arm ESS
``prior_ess_2``, default 5), and the complete robust AP Hyperopt optimization
over ``(mu_prior_tuned, N_init, tp)`` is repeated ``N_RUNS`` times with
different seeds. One row is recorded per run to inspect the variability of the
realized optima ``(mu_prior_tuned, N_init, tp)`` and of the certified outcome.

The methodology and hyperparameters come from the production,
Lipschitz-certified AP pipeline ``experiments/hyperopt_grid_ap.py``: a
configuration-driven optimization phase (``simulate_stats_robust`` /
``compute_scenario_breakdown``), followed by the prespecified staged Lipschitz
certificate (``certify_min_crit_staged``).

Key design decision: ``run_id`` (1..N_RUNS) has exactly the role that
``cell_id`` has in production, especially in all seed streams (``seed_for``).
The study therefore inherits the production seed discipline (fresh, disjoint
seeds, V3) without introducing new seed logic. ``family_size`` remains 90 (from
``production_config.json``): each run is a production-equivalent single-cell
certificate with ``lipschitz_delta = delta_global / 90`` and ``alpha_plan`` for
``d = 90``.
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
    CERTIFICATE_TAIL_RULE,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    AP_SOURCES,
    CERTIFICATE_SOURCES,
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
    planning_quantities,
    run_process_groups,
    runtime_metadata,
    seed_for,
    source_hashes,
    timestamp,
    validate_config,
    wald_lower,
)


BASE = Path(__file__).resolve().parents[1]
FUNCTIONS_DIR = BASE / "functions"
AP_BACKEND = FUNCTIONS_DIR / "simulate_setup_ap_opt_robust.jl"
CERT_BACKEND = FUNCTIONS_DIR / "certification.jl"
RUN_CHECKPOINTS = CHECKPOINT_DIR / "ess_variability_ap"
MCSE_PROTOCOL = "candidate_specific_replicate_keyed_bootstrap_diagnostic_unbuffered_search_v3"
MCSE_BOOTSTRAP_REPLICATES = 2000
SEED_STUDY = "ap_reliability"

# Study-specific defaults (the only values not taken from
# production_config.json).
DEFAULT_K = 0.2
DEFAULT_N_RUNS = 50
DEFAULT_PRIOR_ESS_2 = 5

LIST_COLUMNS = (
    "screen_scenario_powers",
    "screen_scenario_centers",
    "screen_scenario_ens",
    "final_scenario_powers",
    "final_scenario_centers",
    "final_scenario_ens",
    "certificate_tested_crits",
    "certificate_stage_certs",
)


def _space(config: dict[str, Any]) -> dict[str, Any]:
    """Search space: the production AP bounds (prior_ess_2 is fixed)."""
    bounds = config["design"]["bounds"]
    return {
        "mu_prior_tuned": hp.uniform("mu_prior_tuned", *bounds["mu_prior_tuned"]),
        "N_init_raw": n_init_space(hp, bounds),
        "tp": hp.uniform("tp", *bounds["tp"]),
    }


def _checkpoint_path(run_id: int, directory: str | Path = RUN_CHECKPOINTS) -> Path:
    return Path(directory) / f"run_{run_id:03d}.json"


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
    k: float,
    prior_ess_2: int,
    max_evals: int,
    screen_trials: int,
    alpha_plan: float,
) -> str:
    return fingerprint(
        {
            "schema": config["schema_version"],
            "design": config["design"],
            "k": float(k),
            "prior_ess_2": int(prior_ess_2),
            "max_evals": int(max_evals),
            "screen_trials": int(screen_trials),
            "alpha_plan": float(alpha_plan),
            "mcse_protocol": MCSE_PROTOCOL,
            "search_seed_protocol": AP_SEARCH_SEED_PROTOCOL,
            "search_eval_seed_stride": AP_SEARCH_EVAL_STRIDE,
            "search_unit_seed_stride": AP_SEARCH_UNIT_STRIDE,
            "search_seed_base": int(config["seeds"]["search_julia"]),
            "mcse_bootstrap_replicates": MCSE_BOOTSTRAP_REPLICATES,
            "wald_z": float(config["ap"]["wald_z"]),
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "n_init_search": N_INIT_SEARCH_PROTOCOL,
            "sources": source_hashes(AP_SOURCES),
        }
    )


def _certificate_signature(config: dict[str, Any], optimization_signature: str) -> str:
    return fingerprint(
        {
            "schema": config["schema_version"],
            "optimization_signature": optimization_signature,
            "certificate": config["ap"]["certificate"],
            "alpha_target": config["ap"]["alpha_target"],
            "delta_global": config["ap"]["delta_global"],
            "family_size": config["grid"]["family_size"],
            "seed_study": SEED_STUDY,
            "seeds": config["seeds"],
            "tail_rule": CERTIFICATE_TAIL_RULE,
            "sources": source_hashes(CERTIFICATE_SOURCES),
        }
    )


def _empty_optimization_row(
    config: dict[str, Any],
    run_id: int,
    k: float,
    prior_ess_2: int,
    plan: dict[str, Any],
    max_evals: int,
    screen_trials: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    cert = config["ap"]["certificate"]
    controlled_trials = (
        int(cert["looks"])
        * int(cert["n_points"])
        * int(cert["trials_per_point"])
    )
    pilot_trials_total = int(cert["n_points"]) * int(cert["pilot_trials"])
    discrete_diagnostic_trials = 6 * int(cert["pilot_trials"])
    final_power_trials = int(cert["alternative_points"]) * int(
        cert["trials_per_point"]
    )
    diagnostic_alpha_trials = int(cert["diagnostic_trials"])
    return {
        "schema_version": config["schema_version"],
        "test_type": "ap",
        "run_id": int(run_id),
        "k": float(k),
        "prior_ess_1": int(design["prior_ess_1"]),
        # prior_ess_2 is fixed for the study. best_prior_ess_2 repeats it once
        # a design is selected (column kept for the analysis scripts).
        "prior_ess_2": int(prior_ess_2),
        "best_prior_ess_2": None,
        "Tsize": int(design["Tsize"]),
        "run_in": int(design["run_in"]),
        "true_sigma": float(design["true_sigma"]),
        "true_gap": float(design["true_gap"]),
        "treatment_prior_shift": float(design["treatment_prior_shift"]),
        "power_target": float(design["power_target"]),
        "alpha_target": float(plan["alpha_target"]),
        "alpha_plan": float(plan["alpha_plan"]),
        "x_star": int(plan["x_star"]),
        "mesh_allowance": float(plan["mesh_allowance"]),
        "rho": float(plan["rho"]),
        "delta_global": float(plan["delta_global"]),
        "delta_cell": float(plan["delta_cell"]),
        "eta_global": float(plan["eta_global"]),
        "family_size": int(plan["family_size"]),
        "certificate_rounds": int(plan["rounds"]),
        "certificate_looks": int(plan["looks"]),
        "certificate_n_points": int(plan["n_points"]),
        "certificate_trials_per_point": int(plan["trials_per_point"]),
        "certificate_controlled_trials_planned": controlled_trials,
        "certificate_pilot_trials_planned": pilot_trials_total,
        "certificate_discrete_diagnostic_trials_planned": discrete_diagnostic_trials,
        "certificate_final_power_trials_planned": final_power_trials,
        "certificate_diagnostic_alpha_trials_planned": diagnostic_alpha_trials,
        "certificate_total_trials_planned": (
            controlled_trials
            + pilot_trials_total
            + discrete_diagnostic_trials
            + final_power_trials
            + diagnostic_alpha_trials
        ),
        "mcse_protocol": MCSE_PROTOCOL,
        "search_seed_protocol": AP_SEARCH_SEED_PROTOCOL,
        "search_eval_seed_stride": AP_SEARCH_EVAL_STRIDE,
        "search_unit_seed_stride": AP_SEARCH_UNIT_STRIDE,
        "screen_bootstrap_mcse": None,
        "screen_bootstrap_error": None,
        "screen_bootstrap_replicates": MCSE_BOOTSTRAP_REPLICATES,
        "wald_z": float(config["ap"]["wald_z"]),
        "hyperopt_seed": seed_for(config, "hyperopt", SEED_STUDY, run_id),
        # Unbuffered adaptive search threshold, MCSE/LCB are diagnostic only.
        "effective_search_power_threshold": float(design["power_target"]),
        "max_evals": int(max_evals),
        "screen_trials": int(screen_trials),
        "optimization_signature": signature,
        "optimization_complete": True,
        "screen_feasible": False,
        "final_admissible": False,
        "certification_complete": False,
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
        "certified": False,
        "CERT": None,
        "crit_cert": None,
        "crit_adjustment": None,
        "certificate_tested_crits": None,
        "certificate_stage_certs": None,
        "certificate_stages_used": None,
        "certificate_total_trials": None,
        "c_star": None,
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


def _optimize_run(
    jl: Any,
    config: dict[str, Any],
    run_id: int,
    k: float,
    prior_ess_2: int,
    plan: dict[str, Any],
    max_evals: int,
    screen_trials: int,
    signature: str,
) -> dict[str, Any]:
    design = config["design"]
    power_target = float(design["power_target"])
    wald_z = float(config["ap"]["wald_z"])
    penalty_weight = float(design["penalty_weight"])
    trials = Trials()
    evaluations: list[dict[str, Any]] = []  # every Hyperopt evaluation, in order
    best_feasible: dict[str, float | int] | None = None
    best_infeasible: dict[str, float | int] | None = None
    eval_counter = 0
    failed_evals = 0
    ks_array = np.asarray([k], dtype=np.float64)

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
            prior_ess_2=int(candidate["ess"]),
            treatment_prior_shift=float(design["treatment_prior_shift"]),
            crit_method="max",
            power_method="min",
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            alpha_level=float(plan["alpha_plan"]),
            num_trials=int(screen_trials),
        )

    def objective(point: dict[str, float]) -> dict[str, Any]:
        nonlocal eval_counter, failed_evals, best_feasible, best_infeasible
        eval_counter += 1
        seed = ap_search_seed(config, SEED_STUDY, run_id, eval_counter)
        ess_2 = int(prior_ess_2)
        candidate = {
            "mu": float(point["mu_prior_tuned"]),
            "N_raw": float(point["N_init_raw"]),
            "tp": float(point["tp"]),
            "ess": int(ess_2),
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
            rstate=np.random.default_rng(seed_for(config, "hyperopt", SEED_STUDY, run_id)),
            show_progressbar=False,
        )
    except AllTrialsFailed:
        pass

    row = _empty_optimization_row(
        config,
        run_id,
        k,
        prior_ess_2,
        plan,
        max_evals,
        screen_trials,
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
            "diagnostic_best_infeasible_ess": None
            if best_infeasible is None
            else int(best_infeasible["ess"]),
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
    ess_2 = int(best_feasible["ess"])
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
            alpha_level=float(plan["alpha_plan"]),
            num_trials=int(screen_trials),
        )
        scenario_powers = [float(x) for x in powers]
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
        screen_power_lcb = (
            None if screen_bootstrap_mcse is None
            else float(mcse_lower(float(min_power), screen_bootstrap_mcse, wald_z))
        )
        screen_feasible = float(min_power) >= power_target
        row.update(
            {
                "best_mu_prior_tuned": float(best_feasible["mu"]),
                "best_N_init": n_init,
                "best_tp": float(best_feasible["tp"]),
                "best_prior_ess_2": ess_2,
                "search_seed": int(best_feasible["seed"]),
                "screen_avg_ens": float(avg_ens),
                "screen_min_power": float(min_power),
                "screen_bootstrap_mcse": screen_bootstrap_mcse,
                "screen_bootstrap_error": screen_bootstrap_error,
                "screen_power_lcb": screen_power_lcb,
                "effective_search_power_threshold": power_target,
                "screen_crit": float(crit),
                "screen_scenario_powers": scenario_powers,
                "screen_scenario_centers": [float(x) for x in centers],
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
                "best_prior_ess_2": ess_2,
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
        row = _optimize_run(jl=jl, config=config, **task)
        atomic_write_json(_checkpoint_path(int(row["run_id"]), checkpoint_dir), row)
        result_queue.put(row)


def _certificate_run(
    jl: Any, config: dict[str, Any], row: dict[str, Any], signature: str
) -> dict[str, Any]:
    result = dict(row)
    result["certificate_signature"] = signature
    result["certification_complete"] = False
    if not bool(result.get("screen_feasible")):
        result.update(
            {
                "certification_complete": True,
                "certification_skipped": True,
                "certified": False,
                "final_admissible": False,
                "pipeline_status": "not_certified_no_screen_feasible_candidate",
            }
        )
        return result

    design = config["design"]
    ap = config["ap"]
    cert = ap["certificate"]
    seed = seed_for(config, "ap_certificate", SEED_STUDY, int(result["run_id"]))
    start = time.time()
    try:
        values = jl.certify_min_crit_staged(
            float(result["best_mu_prior_tuned"]),
            float(result["best_N_init"]),
            float(result["best_tp"]),
            float(result["k"]),
            int(result["best_prior_ess_2"]),
            ess_1=int(design["prior_ess_1"]),
            Tsize=int(design["Tsize"]),
            run_in=int(design["run_in"]),
            true_sigma=float(design["true_sigma"]),
            alpha_target=float(ap["alpha_target"]),
            true_gap=float(design["true_gap"]),
            lipschitz_delta=float(ap["delta_global"])
            / int(config["grid"]["family_size"]),
            n_points=int(cert["n_points"]),
            cert_trials=int(cert["trials_per_point"]),
            K=int(cert["looks"]),
            pilot_trials=int(cert["pilot_trials"]),
            ha_pts=int(cert["alternative_points"]),
            diag_trials=int(cert["diagnostic_trials"]),
            initial_crit=float(result["screen_crit"]),
            return_details=True,
            seed=int(seed),
        )
        (
            crit_disc,
            power_disc,
            final_avg_ens,
            crit_cert,
            cert_value,
            certified,
            final_min_power,
            c_star,
            alpha_diag,
            stages,
            bracket_width,
            total_trials,
            powers,
            ens_values,
            centers,
            tested_crits,
            stage_certs,
            stage_counts,
            locations,
        ) = values
        scenario_powers = [float(x) for x in powers]
        stages_used = int(round(float(stages)))
        total_trials_used = int(round(float(total_trials)))
        expected_total_trials = (
            6 * int(cert["pilot_trials"])
            + int(cert["n_points"]) * int(cert["pilot_trials"])
            + stages_used
            * int(cert["n_points"])
            * int(cert["trials_per_point"])
            + int(cert["alternative_points"]) * int(cert["trials_per_point"])
            + int(cert["diagnostic_trials"])
        )
        if total_trials_used != expected_total_trials:
            raise RuntimeError(
                "certificate backend trial count mismatch: "
                f"returned {total_trials_used}, expected {expected_total_trials}"
            )
        final_lcb = min_scenario_wald_lower(
            scenario_powers,
            int(cert["trials_per_point"]),
            float(ap["wald_z"]),
        )
        certified_bool = bool(certified)
        power_threshold = power_tolerance_threshold(
            float(final_min_power), int(cert["trials_per_point"]),
            float(design["power_target"]), float(ap["wald_z"]),
        )
        final_admissible = certified_bool and power_is_admissible(
            float(final_min_power), int(cert["trials_per_point"]),
            float(design["power_target"]), float(ap["wald_z"]),
        )
        result.update(
            {
                "certificate_seed": int(seed),
                "certification_complete": True,
                "certification_skipped": False,
                "certification_runtime_seconds": time.time() - start,
                "crit_discrete_diagnostic": float(crit_disc),
                "power_discrete_diagnostic": float(power_disc),
                "crit_cert": float(crit_cert),
                "crit_adjustment": float(crit_cert) - float(result["screen_crit"]),
                "CERT": float(cert_value),
                "certified": certified_bool,
                "c_star": float(c_star),
                "alpha_at_cstar_diagnostic": float(alpha_diag),
                "certificate_stages_used": stages_used,
                "certificate_bracket_width": float(bracket_width),
                "certificate_total_trials": total_trials_used,
                "certificate_tested_crits": [float(x) for x in tested_crits],
                "certificate_stage_certs": [float(x) for x in stage_certs],
                "certificate_stage_counts": [[int(x) for x in c] for c in stage_counts],
                "certificate_locations": [float(x) for x in locations],
                "final_avg_ens": float(final_avg_ens),
                "final_p_star": float(final_avg_ens) / float(design["Tsize"]),
                "final_min_power": float(final_min_power),
                "final_power_lcb": float(final_lcb),
                "final_power_mcse_margin": float(design["power_target"]) - float(power_threshold),
                "final_power_threshold": float(power_threshold),
                "power_admissibility_rule": "power_gte_target_minus_1.96_mcse",
                "final_scenario_powers": scenario_powers,
                "final_scenario_ens": [float(x) for x in ens_values],
                "final_scenario_centers": [float(x) for x in centers],
                "final_admissible": bool(final_admissible),
                "pipeline_status": "final_admissible"
                if final_admissible
                else ("certificate_failed" if not certified_bool else "final_power_failed"),
            }
        )
    except Exception as exc:
        result.update(
            {
                "certification_runtime_seconds": time.time() - start,
                "certification_complete": False,
                "certified": False,
                "final_admissible": False,
                "pipeline_status": "certificate_error",
                "pipeline_error": f"{type(exc).__name__}: {exc}",
            }
        )
    return result


def _certificate_worker(
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    workers: int,
    checkpoint_dir: str,
    result_queue: Any,
) -> None:
    _set_worker_environment(workers)
    from juliacall import Main as jl

    jl.include(str(CERT_BACKEND))
    for row in tasks:
        signature = _certificate_signature(config, row["optimization_signature"])
        result = _certificate_run(jl, config, row, signature)
        atomic_write_json(_checkpoint_path(int(result["run_id"]), checkpoint_dir), result)
        result_queue.put(result)



def _write_table(
    config: dict[str, Any],
    run_ids: list[int],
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
        "software_certificate_backend_sha256": file_sha256(CERT_BACKEND),
    }
    rows = []
    for run_id in run_ids:
        row = load_checkpoint(_checkpoint_path(run_id, checkpoint_dir))
        if row is None:
            raise RuntimeError(f"missing checkpoint for run {run_id}")
        rows.append(row)
    rows.sort(key=lambda x: int(x["run_id"]))
    if out:
        latest = Path(out)
    elif phase == "optimize":
        latest = RESULTS_DIR / "ess_variability_ap_candidates.csv"
    else:
        latest = RESULTS_DIR / "ess_variability_ap.csv"
    write_result_tables(latest, rows, "run_id", LIST_COLUMNS, software_columns)
    return latest


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.max_evals is not None:
        config["design"]["max_evals"] = int(args.max_evals)
    if args.screen_trials is not None:
        config["ap"]["screen_trials"] = int(args.screen_trials)
    cert = config["ap"]["certificate"]
    if args.cert_n_points is not None:
        cert["n_points"] = int(args.cert_n_points)
    if args.cert_trials is not None:
        cert["trials_per_point"] = int(args.cert_trials)
    if args.cert_looks is not None:
        cert["looks"] = int(args.cert_looks)
    if args.pilot_trials is not None:
        cert["pilot_trials"] = int(args.pilot_trials)
    if args.diag_trials is not None:
        cert["diagnostic_trials"] = int(args.diag_trials)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("optimize", "certify", "all"), default="all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--k", type=float, default=DEFAULT_K)
    parser.add_argument("--n-runs", type=int, default=DEFAULT_N_RUNS)
    parser.add_argument("--prior-ess-2", type=int, default=DEFAULT_PRIOR_ESS_2)
    parser.add_argument("--max-evals", type=int, default=None)
    parser.add_argument("--screen-trials", type=int, default=None)
    parser.add_argument("--cert-n-points", type=int, default=None)
    parser.add_argument("--cert-trials", type=int, default=None)
    parser.add_argument("--cert-looks", type=int, default=None)
    parser.add_argument("--pilot-trials", type=int, default=None)
    parser.add_argument("--diag-trials", type=int, default=None)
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

    k = float(args.k)
    n_runs = max(1, int(args.n_runs))
    prior_ess_2 = int(args.prior_ess_2)
    if prior_ess_2 < 1:
        raise ValueError("--prior-ess-2 must be positive")
    run_ids = list(range(1, n_runs + 1))

    parallel = config["parallel"]
    n_parallel = int(args.n_parallel or parallel["processes"])
    julia_workers = int(parallel["julia_workers_per_process"] if args.julia_workers is None
                        else args.julia_workers)
    max_evals = int(config["design"]["max_evals"])
    screen_trials = int(config["ap"]["screen_trials"])
    checkpoint_dir = Path(args.checkpoint_dir or RUN_CHECKPOINTS)

    # Planning quantities depend only on k (not on prior_ess_2).
    plan = planning_quantities(k, config)
    if args.phase in ("optimize", "all"):
        signature = _optimization_signature(
            config, k, prior_ess_2, max_evals, screen_trials,
            float(plan["alpha_plan"]),
        )
        tasks = []
        for run_id in run_ids:
            existing = load_checkpoint(_checkpoint_path(run_id, checkpoint_dir))
            if existing and not args.force:
                if existing.get("optimization_signature") != signature:
                    raise RuntimeError(
                        f"run {run_id} checkpoint has incompatible optimization "
                        "settings; use --force to replace it"
                    )
                if existing.get("optimization_complete"):
                    continue
            tasks.append(
                {
                    "run_id": run_id,
                    "k": k,
                    "prior_ess_2": prior_ess_2,
                    "plan": plan,
                    "max_evals": max_evals,
                    "screen_trials": screen_trials,
                    "signature": signature,
                }
            )
        run_process_groups(
            _optimization_worker,
            tasks,
            (config, julia_workers, str(checkpoint_dir)),
            n_parallel,
        )

    if args.phase in ("certify", "all"):
        tasks = []
        for run_id in run_ids:
            row = load_checkpoint(_checkpoint_path(run_id, checkpoint_dir))
            if row is None or not row.get("optimization_complete"):
                raise RuntimeError(f"run {run_id} has no completed AP optimization")
            if row.get("mcse_protocol") != MCSE_PROTOCOL:
                raise RuntimeError(
                    f"run {run_id} checkpoint uses an incompatible MCSE protocol; "
                    "rerun the optimization phase"
                )
            expected_optimization_signature = _optimization_signature(
                config, k, prior_ess_2, max_evals, screen_trials,
                float(plan["alpha_plan"]),
            )
            if row.get("optimization_signature") != expected_optimization_signature:
                raise RuntimeError(
                    f"run {run_id} optimization checkpoint does not match the "
                    "current AP search protocol; rerun the optimization phase"
                )
            signature = _certificate_signature(config, row["optimization_signature"])
            if row.get("certificate_signature") not in (None, signature):
                raise RuntimeError(
                    f"run {run_id} checkpoint has incompatible certificate settings; "
                    "start a new prespecified run rather than adding a look"
                )
            if row.get("certification_complete") and not args.force:
                continue
            if not row.get("screen_feasible"):
                row = _certificate_run(None, config, row, signature)
                atomic_write_json(_checkpoint_path(run_id, checkpoint_dir), row)
            else:
                tasks.append(row)
        run_process_groups(
            _certificate_worker,
            tasks,
            (config, julia_workers, str(checkpoint_dir)),
            n_parallel,
        )

    latest = _write_table(config, run_ids, args.phase, args.out, checkpoint_dir)
    metadata = runtime_metadata(config)
    metadata.update(
        {
            "phase": args.phase,
            "k": k,
            "n_runs": n_runs,
            "prior_ess_2": prior_ess_2,
            "run_ids": run_ids,
            "output": str(latest.resolve()),
            "ap_backend_sha256": file_sha256(AP_BACKEND),
            "certificate_backend_sha256": file_sha256(CERT_BACKEND),
        }
    )
    metadata_dir = Path(args.out).resolve().parent if args.out else RESULTS_DIR
    atomic_write_json(
        metadata_dir / f"ess_variability_ap_run_metadata_{timestamp()}.json",
        metadata,
    )
    rows = [
        load_checkpoint(_checkpoint_path(run_id, checkpoint_dir))
        for run_id in run_ids
    ]
    errors = [row for row in rows if row and str(row.get("pipeline_status", "")).endswith("_error")]
    print(f"AP ESS-variability phase={args.phase} complete: {len(rows)} runs -> {latest}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} runs ended with pipeline errors")


if __name__ == "__main__":
    main()
