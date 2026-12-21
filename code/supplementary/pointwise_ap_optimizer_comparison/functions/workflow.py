"""Configuration, task identities, seeds, and atomic I/O for the comparison."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = BASE_DIR / "production_config.json"
DEFAULT_CHECKPOINT_DIR = BASE_DIR / "results" / "generated" / "checkpoints"
SUPPORTED_METHODS = (
    "hyperopt_tpe",
    "random_search",
    "latin_hypercube",
    "gp_ucb",
)


@dataclass(frozen=True)
class Budget:
    id: str
    initial_evals: int
    followup_evals: int

    @property
    def total_evals(self) -> int:
        return self.initial_evals + self.followup_evals


@dataclass(frozen=True)
class Task:
    task_index: int
    method: str
    budget: Budget
    run_id: int

    @property
    def run_key(self) -> str:
        return f"{self.method}__{self.budget.id}__run_{self.run_id:03d}"


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    config["_config_path"] = str(config_path.resolve())
    return config


def validate_config(config: dict[str, Any]) -> None:
    design = config["design"]
    optimization = config["optimization"]
    methods = list(config["methods"])

    if len(methods) != len(set(methods)) or not methods:
        raise ValueError("methods must be non-empty and unique")
    unknown = sorted(set(methods) - set(SUPPORTED_METHODS))
    if unknown:
        raise ValueError(f"unsupported methods: {unknown}")

    # The reused Julia backend fixes these DGP values internally.  Reject drift
    # rather than silently claiming to simulate a configuration it does not.
    expected = {
        "null_control_mean": 0.0,
        "null_treatment_mean": 0.0,
        "alternative_control_mean": 0.0,
        "alternative_treatment_mean": -0.5,
        "true_sigma": 0.9,
        "Tsize": 140,
        "run_in": 140,
        "prior_ess_1": 2,
        "prior_ess_2": 2,
        "treatment_prior_shift": 0.0,
    }
    for name, value in expected.items():
        observed = design[name]
        if isinstance(value, float):
            matches = math.isclose(float(observed), value, rel_tol=0.0, abs_tol=1e-12)
        else:
            matches = observed == value
        if not matches:
            raise ValueError(
                f"design.{name}={observed!r} is incompatible with the pointwise backend "
                f"(expected {value!r})"
            )

    if not 0.0 < float(design["alpha_level"]) < 1.0:
        raise ValueError("design.alpha_level must lie in (0, 1)")
    if not 0.0 < float(optimization["power_threshold"]) < 1.0:
        raise ValueError("optimization.power_threshold must lie in (0, 1)")
    if int(optimization["num_trials"]) < 1 or int(optimization["n_runs"]) < 1:
        raise ValueError("num_trials and n_runs must be positive")
    if float(optimization["penalty_weight"]) < 0.0:
        raise ValueError("penalty_weight must be non-negative")

    bounds = design["bounds"]
    for name in ("m0", "N_init", "c"):
        lo, hi = bounds[name]
        if float(lo) >= float(hi):
            raise ValueError(f"invalid bounds for {name}")
    n_lo, n_hi = map(int, bounds["N_init"])
    if n_lo % 2 or n_hi % 2:
        raise ValueError("N_init bounds must be even")
    if n_lo < 2 or n_hi > int(design["Tsize"]):
        raise ValueError("N_init bounds must lie within the trial size")

    budgets = budgets_from_config(config)
    if len({budget.id for budget in budgets}) != len(budgets):
        raise ValueError("budget ids must be unique")
    if len({budget.total_evals for budget in budgets}) != len(budgets):
        raise ValueError("total evaluation budgets must be unique")


def budgets_from_config(config: dict[str, Any]) -> list[Budget]:
    budgets: list[Budget] = []
    for raw in config["optimization"]["budgets"]:
        budget = Budget(
            id=str(raw["id"]),
            initial_evals=int(raw["initial_evals"]),
            followup_evals=int(raw["followup_evals"]),
        )
        if budget.initial_evals < 1 or budget.followup_evals < 0:
            raise ValueError(f"invalid budget {budget.id}")
        budgets.append(budget)
    if not budgets:
        raise ValueError("at least one budget is required")
    return budgets


def production_tasks(config: dict[str, Any]) -> list[Task]:
    tasks: list[Task] = []
    index = 0
    for method in config["methods"]:
        for budget in budgets_from_config(config):
            for run_id in range(1, int(config["optimization"]["n_runs"]) + 1):
                index += 1
                tasks.append(Task(index, str(method), budget, run_id))
    return tasks


def unit_to_params(unit: Iterable[float], config: dict[str, Any]) -> dict[str, float | int]:
    values = np.asarray(list(unit), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("unit point must contain three finite values")
    values = np.clip(values, 0.0, 1.0)
    bounds = config["design"]["bounds"]

    m0_lo, m0_hi = map(float, bounds["m0"])
    c_lo, c_hi = map(float, bounds["c"])
    n_lo, n_hi = map(int, bounds["N_init"])
    n_values = (n_hi - n_lo) // 2 + 1
    n_index = min(n_values - 1, int(math.floor(values[1] * n_values)))

    return {
        "m0": m0_lo + values[0] * (m0_hi - m0_lo),
        "N_init": n_lo + 2 * n_index,
        "c": c_lo + values[2] * (c_hi - c_lo),
    }


def deterministic_seed(
    config: dict[str, Any], stream: str, *parts: object, bits: int = 63
) -> int:
    if bits < 8 or bits > 63:
        raise ValueError("bits must lie in [8, 63]")
    payload = "|".join(
        [str(int(config["seeds"]["master"])), str(stream), *(str(x) for x in parts)]
    ).encode()
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    value &= (1 << bits) - 1
    return max(1, value)


def algorithm_seed(config: dict[str, Any], task: Task) -> int:
    return deterministic_seed(
        config, "algorithm", task.method, task.budget.id, task.run_id, bits=31
    )


def simulation_seed(config: dict[str, Any], task: Task, eval_index: int) -> int:
    # Deliberately excludes method: methods within the same run/budget use
    # common simulation streams at a given evaluation index.
    return deterministic_seed(
        config,
        "search_simulation",
        task.budget.id,
        task.run_id,
        eval_index,
        bits=60,
    )


def final_recheck_seed(config: dict[str, Any], task: Task) -> int:
    # Also paired across methods; distinct from every search-evaluation stream.
    return deterministic_seed(
        config, "final_recheck", task.budget.id, task.run_id, bits=60
    )


def checkpoint_path(checkpoint_dir: Path, task: Task) -> Path:
    return checkpoint_dir / task.method / task.budget.id / f"run_{task.run_id:03d}.json"


def config_signature(config: dict[str, Any]) -> str:
    # Parallel execution changes runtime only.  Excluding it allows a stopped
    # study to resume under a different process/worker split without treating
    # statistically identical checkpoints as incompatible.
    ignored = {"parallel", "resume_compatible_config_signatures"}
    payload = {
        k: v
        for k, v in config.items()
        if not k.startswith("_") and k not in ignored
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def config_signature_is_compatible(
    config: dict[str, Any], observed: object
) -> bool:
    if observed == config_signature(config):
        return True
    legacy = {
        str(value)
        for value in config.get("resume_compatible_config_signatures", [])
    }
    return isinstance(observed, str) and observed in legacy


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, target)


def atomic_write_csv(path: str | os.PathLike[str], rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    fieldnames = sorted({key for row in rows for key in row})
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([_json_safe(row) for row in rows])
    os.replace(temporary, target)


def load_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    target = Path(path)
    if not target.exists():
        return None
    with target.open(encoding="utf-8") as handle:
        return json.load(handle)


def runtime_metadata(config: dict[str, Any], backend_path: Path) -> dict[str, Any]:
    commit = ""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(BASE_DIR), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": commit,
        "config_signature": config_signature(config),
        "backend_sha256": file_sha256(backend_path),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
