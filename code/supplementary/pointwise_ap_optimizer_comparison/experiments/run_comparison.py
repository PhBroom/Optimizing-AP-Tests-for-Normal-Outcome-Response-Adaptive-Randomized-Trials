#!/usr/bin/env python3
"""Run restartable pointwise AP optimizer-comparison tasks."""

from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
FUNCTIONS_DIR = BASE_DIR / "functions"
sys.path.insert(0, str(FUNCTIONS_DIR))

from optimizers import run_optimizer, select_candidate  # noqa: E402
from workflow import (  # noqa: E402
    DEFAULT_CHECKPOINT_DIR,
    Task,
    algorithm_seed,
    atomic_write_json,
    checkpoint_path,
    config_signature_is_compatible,
    file_sha256,
    final_recheck_seed,
    load_checkpoint,
    load_config,
    production_tasks,
    runtime_metadata,
    simulation_seed,
    unit_to_params,
    validate_config,
)


JULIA_FILE = FUNCTIONS_DIR / "simulate_pointwise_ap.jl"


def _parse_csv(value: str | None) -> set[str] | None:
    if value is None:
        return None
    parsed = {item.strip() for item in value.split(",") if item.strip()}
    if not parsed:
        raise ValueError("expected a non-empty comma-separated value")
    return parsed


def _parse_runs(value: str | None) -> set[int] | None:
    if value is None:
        return None
    runs: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo, hi = (int(part) for part in item.split("-", 1))
            if lo > hi:
                raise ValueError(f"invalid run range: {item}")
            runs.update(range(lo, hi + 1))
        else:
            runs.add(int(item))
    if not runs or min(runs) < 1:
        raise ValueError("run ids must be positive")
    return runs


def _smoke_config(config: dict[str, Any], num_trials: int) -> dict[str, Any]:
    smoke = copy.deepcopy(config)
    smoke["optimization"]["num_trials"] = int(num_trials)
    smoke["optimization"]["n_runs"] = 1
    smoke["optimization"]["budgets"] = [
        {"id": "smoke_i1_f1", "initial_evals": 1, "followup_evals": 1}
    ]
    smoke["parallel"] = {"processes": 1, "julia_workers_per_process": 1}
    validate_config(smoke)
    return smoke


def _simulate(
    jl: Any,
    config: dict[str, Any],
    params: dict[str, float | int],
    *,
    seed: int,
) -> dict[str, float]:
    design = config["design"]
    optimization = config["optimization"]
    avg_ens, power, crit, p_star = jl.simulate_pointwise_ap(
        [
            float(params["m0"]),
            float(params["N_init"]),
            float(params["c"]),
        ],
        seed=int(seed),
        prior_ess_1=int(design["prior_ess_1"]),
        prior_ess_2=int(design["prior_ess_2"]),
        treatment_prior_shift=float(design["treatment_prior_shift"]),
        Tsize=int(design["Tsize"]),
        run_in=int(design["run_in"]),
        alpha_level=float(design["alpha_level"]),
        num_trials=int(optimization["num_trials"]),
    )
    return {
        "avg_ens": float(avg_ens),
        "power": float(power),
        "crit": float(crit),
        "p_star": float(p_star),
    }


def _execute_task(
    jl: Any,
    config: dict[str, Any],
    task: Task,
    checkpoint_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    optimization = config["optimization"]
    threshold = float(optimization["power_threshold"])
    penalty_weight = float(optimization["penalty_weight"])
    started = time.perf_counter()

    def evaluate(unit: np.ndarray, eval_index: int, phase: str) -> dict[str, Any]:
        params = unit_to_params(unit, config)
        seed = simulation_seed(config, task, eval_index)
        base = {
            "eval_index": int(eval_index),
            "phase": str(phase),
            "u_m0": float(unit[0]),
            "u_n": float(unit[1]),
            "u_c": float(unit[2]),
            **params,
            "simulation_seed": int(seed),
        }
        try:
            simulated = _simulate(jl, config, params, seed=seed)
            penalty = penalty_weight * max(0.0, threshold - simulated["power"])
            # Optimize the prespecified patient-benefit estimand p* directly.
            # The power constraint is represented by the same deterministic
            # penalty for all four search implementations; final selection is
            # nevertheless based on raw feasibility and p*, not on this loss.
            loss = -simulated["p_star"] + penalty
            return {
                **base,
                **simulated,
                "feasible": simulated["power"] >= threshold,
                "penalty": float(penalty),
                "loss": float(loss),
                "target": float(-loss),
                "crashed": False,
                "error": "",
            }
        except Exception as exc:
            return {
                **base,
                "avg_ens": None,
                "power": None,
                "crit": None,
                "p_star": None,
                "feasible": False,
                "penalty": None,
                "loss": 1.0e18,
                "target": -1.0e18,
                "crashed": True,
                "error": f"{type(exc).__name__}: {exc}",
            }

    search_started = time.perf_counter()
    evaluations = run_optimizer(
        task.method,
        task.budget,
        evaluate,
        algorithm_seed=algorithm_seed(config, task),
        gp_kappa=float(config["gp_ucb"]["kappa"]),
    )
    search_runtime = time.perf_counter() - search_started
    selected, search_feasible_found = select_candidate(evaluations)

    final_runtime = 0.0
    if selected is None:
        final = {
            "final_recheck_seed": None,
            "final_avg_ens": None,
            "final_power": None,
            "final_crit": None,
            "final_p_star": None,
            "final_feasible": False,
            "final_error": "no evaluable candidate",
        }
    else:
        recheck_seed = final_recheck_seed(config, task)
        final_started = time.perf_counter()
        try:
            simulated = _simulate(jl, config, selected, seed=recheck_seed)
            final = {
                "final_recheck_seed": int(recheck_seed),
                "final_avg_ens": simulated["avg_ens"],
                "final_power": simulated["power"],
                "final_crit": simulated["crit"],
                "final_p_star": simulated["p_star"],
                "final_feasible": simulated["power"] >= threshold,
                "final_error": "",
            }
        except Exception as exc:
            final = {
                "final_recheck_seed": int(recheck_seed),
                "final_avg_ens": None,
                "final_power": None,
                "final_crit": None,
                "final_p_star": None,
                "final_feasible": False,
                "final_error": f"{type(exc).__name__}: {exc}",
            }
        final_runtime = time.perf_counter() - final_started

    selected_fields = {
        "selected_eval_index": None if selected is None else selected["eval_index"],
        "selected_m0": None if selected is None else selected["m0"],
        "selected_N_init": None if selected is None else selected["N_init"],
        "selected_c": None if selected is None else selected["c"],
        "selected_search_avg_ens": None if selected is None else selected["avg_ens"],
        "selected_search_power": None if selected is None else selected["power"],
        "selected_search_crit": None if selected is None else selected["crit"],
        "selected_search_p_star": None if selected is None else selected["p_star"],
        "selected_search_feasible": False
        if selected is None
        else bool(selected["feasible"]),
    }
    completed = selected is not None and final["final_p_star"] is not None
    result = {
        "status": "complete" if completed else "failed",
        "schema_version": config["schema_version"],
        "run_key": task.run_key,
        "task_index": task.task_index,
        "method": task.method,
        "budget_id": task.budget.id,
        "initial_evals": task.budget.initial_evals,
        "followup_evals": task.budget.followup_evals,
        "total_evals": task.budget.total_evals,
        "run_id": task.run_id,
        "algorithm_seed": algorithm_seed(config, task),
        "num_trials_per_distribution": int(optimization["num_trials"]),
        "power_threshold": threshold,
        "search_feasible_found": bool(search_feasible_found),
        "n_crashed_evals": sum(bool(row["crashed"]) for row in evaluations),
        "search_runtime_seconds": search_runtime,
        "final_runtime_seconds": final_runtime,
        "runtime_seconds": time.perf_counter() - started,
        **selected_fields,
        **final,
        "evaluations": evaluations,
        "metadata": metadata,
    }
    atomic_write_json(checkpoint_path(checkpoint_dir, task), result)
    if not completed:
        raise RuntimeError(
            f"{task.run_key} produced no final result: {final['final_error']}"
        )
    return result


def _worker(
    tasks: list[Task],
    config: dict[str, Any],
    checkpoint_dir: str,
    julia_workers: int,
    result_queue: Any,
) -> None:
    os.environ["JULIA_NUM_WORKERS"] = str(int(julia_workers))
    os.environ["JULIA_NUM_THREADS"] = "1"
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

    try:
        from juliacall import Main as jl

        jl.include(str(JULIA_FILE))
        metadata = runtime_metadata(config, JULIA_FILE)
        metadata["julia_version"] = str(jl.seval("VERSION"))
        for task in tasks:
            try:
                result = _execute_task(
                    jl, config, task, Path(checkpoint_dir), metadata
                )
                result_queue.put(
                    {
                        "ok": True,
                        "run_key": task.run_key,
                        "final_p_star": result["final_p_star"],
                        "final_power": result["final_power"],
                    }
                )
            except Exception:
                result_queue.put(
                    {
                        "ok": False,
                        "run_key": task.run_key,
                        "error": traceback.format_exc(),
                    }
                )
    except Exception:
        error = traceback.format_exc()
        for task in tasks:
            result_queue.put({"ok": False, "run_key": task.run_key, "error": error})


def _run_groups(
    tasks: list[Task],
    config: dict[str, Any],
    checkpoint_dir: Path,
    n_parallel: int,
    julia_workers: int,
) -> list[dict[str, Any]]:
    if not tasks:
        return []
    ctx = mp.get_context("spawn")
    width = min(max(1, int(n_parallel)), len(tasks))
    groups = [tasks[index::width] for index in range(width)]
    result_queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_worker,
            args=(group, config, str(checkpoint_dir), julia_workers, result_queue),
        )
        for group in groups
        if group
    ]
    for process in processes:
        process.start()

    results: list[dict[str, Any]] = []
    while len(results) < len(tasks):
        try:
            item = result_queue.get(timeout=5)
            results.append(item)
            if item["ok"]:
                print(
                    f"[{len(results)}/{len(tasks)}] {item['run_key']} "
                    f"p*={item['final_p_star']} power={item['final_power']}",
                    flush=True,
                )
            else:
                print(
                    f"[{len(results)}/{len(tasks)}] FAILED {item['run_key']}",
                    flush=True,
                )
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break
    for process in processes:
        process.join()
    if len(results) != len(tasks):
        raise RuntimeError(f"received {len(results)}/{len(tasks)} worker results")
    failures = [item for item in results if not item["ok"]]
    if failures:
        details = "\n".join(
            f"{item['run_key']}:\n{item['error']}" for item in failures[:3]
        )
        raise RuntimeError(f"{len(failures)} task(s) failed:\n{details}")
    return results


def _select_tasks(config: dict[str, Any], args: argparse.Namespace) -> list[Task]:
    tasks = production_tasks(config)
    if args.task_id is not None:
        matches = [task for task in tasks if task.task_index == args.task_id]
        if not matches:
            raise ValueError(f"task-id {args.task_id} is outside 1..{len(tasks)}")
        return matches
    methods = _parse_csv(args.methods)
    budgets = _parse_csv(args.budgets)
    runs = _parse_runs(args.runs)
    if methods is not None:
        unknown = methods - set(config["methods"])
        if unknown:
            raise ValueError(f"unknown methods: {sorted(unknown)}")
        tasks = [task for task in tasks if task.method in methods]
    if budgets is not None:
        known = {task.budget.id for task in tasks}
        unknown = budgets - known
        if unknown:
            raise ValueError(f"unknown budgets: {sorted(unknown)}")
        tasks = [task for task in tasks if task.budget.id in budgets]
    if runs is not None:
        max_run = int(config["optimization"]["n_runs"])
        if max(runs) > max_run:
            raise ValueError(f"requested run exceeds configured n_runs={max_run}")
        tasks = [task for task in tasks if task.run_id in runs]
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(BASE_DIR / "production_config.json"))
    parser.add_argument("--methods", help="comma-separated method names")
    parser.add_argument("--budgets", help="comma-separated budget ids")
    parser.add_argument("--runs", help="run ids, e.g. 1-10,25")
    parser.add_argument("--task-id", type=int, help="one-based production task index")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--n-parallel", type=int)
    parser.add_argument("--julia-workers", type=int)
    parser.add_argument("--num-trials", type=int, help="override trials per H0/H1 call")
    parser.add_argument("--force", action="store_true", help="recompute selected tasks")
    parser.add_argument("--smoke", action="store_true", help="tiny plumbing run")
    parser.add_argument("--smoke-trials", type=int, default=100)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.smoke:
        config = _smoke_config(config, args.smoke_trials)
    elif args.num_trials is not None:
        config["optimization"]["num_trials"] = int(args.num_trials)
        validate_config(config)

    tasks = _select_tasks(config, args)
    checkpoint_dir = Path(
        args.checkpoint_dir
        or (
            BASE_DIR / "results" / "generated" / "smoke_checkpoints"
            if args.smoke
            else DEFAULT_CHECKPOINT_DIR
        )
    )
    backend_signature = file_sha256(JULIA_FILE)
    pending: list[Task] = []
    for task in tasks:
        existing = load_checkpoint(checkpoint_path(checkpoint_dir, task))
        if existing is None or args.force:
            pending.append(task)
            continue
        observed = existing.get("metadata", {}).get("config_signature")
        observed_backend = existing.get("metadata", {}).get("backend_sha256")
        if not config_signature_is_compatible(config, observed) or (
            observed_backend != backend_signature
        ):
            raise RuntimeError(
                f"incompatible checkpoint for {task.run_key}; use a separate "
                "checkpoint directory or --force"
            )
        if existing.get("status") != "complete":
            print(f"[retry] {task.run_key}", flush=True)
            pending.append(task)
            continue
        print(f"[skip] {task.run_key}", flush=True)

    n_parallel = int(args.n_parallel or config["parallel"]["processes"])
    julia_workers = int(
        args.julia_workers or config["parallel"]["julia_workers_per_process"]
    )
    print(
        f"Selected {len(tasks)} task(s); {len(pending)} pending; "
        f"{n_parallel} Python process(es) x {julia_workers} Julia worker(s)",
        flush=True,
    )
    _run_groups(
        pending,
        config,
        checkpoint_dir,
        n_parallel=n_parallel,
        julia_workers=julia_workers,
    )
    print(f"Checkpoints: {checkpoint_dir}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
