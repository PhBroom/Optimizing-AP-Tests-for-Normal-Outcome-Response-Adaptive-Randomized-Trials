"""Shared configuration, mathematics, seeds, and atomic I/O for the comparison."""

from __future__ import annotations

import json
import hashlib
import math
import multiprocessing as mp
import os
import platform
import queue
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import beta, binom, norm


# This module lives in Optimization/functions/, so the folder root is one level
# up. Results are split: delivered/ holds the production results that the R
# analyses read, generated/ is the write target of every run started from here
# and ships empty.
BASE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = BASE / "production_config.json"
DELIVERED_DIR = BASE / "results" / "delivered"
RESULTS_DIR = BASE / "results" / "generated"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

# Backend and helper files of each phase. Their hashes enter the checkpoint
# signatures, so a checkpoint written by other code is rejected.
_FUNCTIONS = BASE / "functions"
AP_SOURCES = (_FUNCTIONS / "simulate_setup_ap_opt_robust.jl", Path(__file__).resolve())
CERTIFICATE_SOURCES = (
    _FUNCTIONS / "certification.jl",
    _FUNCTIONS / "worst_case_backend.jl",
    _FUNCTIONS / "misspec_sim.jl",
    Path(__file__).resolve(),
)
RANDOMIZATION_TEST_SOURCES = (
    _FUNCTIONS / "simulate_setup_randomization_test_opt_robust.jl",
    Path(__file__).resolve(),
)

# Per-location CP tail of the staged certificate: only the two locations
# around the maximiser have to be covered (neighbour argument, WP5), so
# rho = delta / (2 D K) (certify_min_crit_staged: (lipschitz_delta / K) / 2).
CERTIFICATE_TAIL_RULE = "neighbour_pair_delta_over_2DK"
# N_init is searched directly over the even integers lo, lo + 2, ..., hi with
# equal prior weight: hp.quniform(lo - 1, hi + 1, 2) (see n_init_space).
N_INIT_SEARCH_PROTOCOL = "even_integers_equal_weight_quniform_v1"


def n_init_space(hp: Any, bounds: dict[str, Any]) -> Any:
    lo, hi = (int(x) for x in bounds["N_init_raw"])
    return hp.quniform("N_init_raw", lo - 1, hi + 1, 2)


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    config["_config_path"] = str(config_path.resolve())
    return config


def validate_config(config: dict[str, Any]) -> None:
    ks = [float(x) for x in config["grid"]["k"]]
    ess = [int(x) for x in config["grid"]["prior_ess_2"]]
    family_size = int(config["grid"]["family_size"])
    if len(set(ks)) != len(ks) or len(set(ess)) != len(ess):
        raise ValueError("grid values must be unique")
    if family_size != len(ks) * len(ess):
        raise ValueError("family_size must equal len(k) * len(prior_ess_2)")
    if sorted(ks) != ks or sorted(ess) != ess:
        raise ValueError("grid values must be sorted")
    ap = config["ap"]
    cert = ap["certificate"]
    if int(cert["rounds"]) != 1:
        raise ValueError("the prespecified workflow permits exactly one certificate round")
    for name in ("alpha_target", "delta_global", "eta_global"):
        value = float(ap[name])
        if not 0.0 < value < 1.0:
            raise ValueError(f"ap.{name} must lie in (0, 1)")
    if float(ap["wald_z"]) < 0.0:
        raise ValueError("ap.wald_z must be non-negative")
    if int(cert["looks"]) < 1 or int(cert["n_points"]) < 2:
        raise ValueError("certificate looks and grid size are invalid")
    if int(cert["trials_per_point"]) < 1:
        raise ValueError("certificate trials_per_point must be positive")
    n_lo, n_hi = config["design"]["bounds"]["N_init_raw"]
    if not (n_lo == int(n_lo) and n_hi == int(n_hi) and int(n_lo) % 2 == 0
            and int(n_hi) % 2 == 0 and 4 <= n_lo < n_hi):
        raise ValueError("design.bounds.N_init_raw must be even integers 4 <= lo < hi")
    # The disjoint phase ranges of the seed layout (see SEED_STUDIES) hold for
    # seed bases in these ranges.
    seeds = config["seeds"]
    if not 0 < int(seeds["search_julia"]) < 1_000_000_000:
        raise ValueError("seeds.search_julia must lie in (0, 1e9)")
    if not 1_000_000 <= int(seeds["ap_certificate"]) <= 4_000_000:
        raise ValueError("seeds.ap_certificate must lie in [1e6, 4e6]")
    if not 0 < int(seeds["randomization_test_verification"]) < 1_000_000_000:
        raise ValueError("seeds.randomization_test_verification must lie in (0, 1e9)")


def validate_checkpoint_cell(
    row: dict[str, Any],
    config: dict[str, Any],
    cell_id: int,
    k: float,
    ess_2: int,
    test_type: str,
) -> None:
    """Reject stale checkpoints before a later statistical phase is run."""
    design = config["design"]
    expected: dict[str, Any] = {
        "test_type": str(test_type),
        "cell_id": int(cell_id),
        "k": float(k),
        "prior_ess_1": int(design["prior_ess_1"]),
        "prior_ess_2": int(ess_2),
        "Tsize": int(design["Tsize"]),
        "run_in": int(design["run_in"]),
        "true_sigma": float(design["true_sigma"]),
        "true_gap": float(design["true_gap"]),
        "treatment_prior_shift": float(design["treatment_prior_shift"]),
        "power_target": float(design["power_target"]),
    }
    mismatches: list[str] = []
    for name, value in expected.items():
        observed = row.get(name)
        if isinstance(value, float):
            try:
                matches = math.isclose(float(observed), value, rel_tol=0.0, abs_tol=1e-12)
            except (TypeError, ValueError):
                matches = False
        else:
            matches = observed == value
        if not matches:
            mismatches.append(f"{name}={observed!r} (expected {value!r})")
    if mismatches:
        raise RuntimeError(
            "checkpoint is incompatible with the requested cell/configuration: "
            + "; ".join(mismatches)
        )


def production_cells(
    config: dict[str, Any],
    ks: Iterable[float] | None = None,
    ess2: Iterable[int] | None = None,
) -> list[tuple[int, float, int]]:
    full_ks = [float(x) for x in config["grid"]["k"]]
    full_ess = [int(x) for x in config["grid"]["prior_ess_2"]]
    chosen_ks = full_ks if ks is None else [float(x) for x in ks]
    chosen_ess = full_ess if ess2 is None else [int(x) for x in ess2]
    unknown_ks = [x for x in chosen_ks if not any(math.isclose(x, y) for y in full_ks)]
    unknown_ess = [x for x in chosen_ess if x not in full_ess]
    if unknown_ks or unknown_ess:
        raise ValueError(f"requested values outside production grid: k={unknown_ks}, ess2={unknown_ess}")
    cells: list[tuple[int, float, int]] = []
    for k in chosen_ks:
        k_index = next(i for i, x in enumerate(full_ks) if math.isclose(k, x))
        for e in chosen_ess:
            e_index = full_ess.index(e)
            cell_id = k_index * len(full_ess) + e_index + 1
            cells.append((cell_id, float(full_ks[k_index]), int(e)))
    return cells


def planning_quantities(k: float, config: dict[str, Any]) -> dict[str, float | int]:
    """Exact proof-informed alpha planning calculation for the full family."""
    ap = config["ap"]
    cert = ap["certificate"]
    design = config["design"]
    d = int(config["grid"]["family_size"])
    r = int(cert["rounds"])
    looks = int(cert["looks"])
    n_points = int(cert["n_points"])
    n_trials = int(cert["trials_per_point"])
    alpha0 = float(ap["alpha_target"])
    delta = float(ap["delta_global"])
    eta = float(ap["eta_global"])
    # AP_T^next is evaluated after all Tsize outcomes have updated the posterior.
    m = int(design["Tsize"])
    mesh = math.sqrt(m) * float(k) / (n_points - 1)
    rho = delta / (2 * d * r * looks)          # CERTIFICATE_TAIL_RULE
    j = d * r * looks * n_points               # all location-stage pairs: K * sum_d m_d
    target_probit = norm.ppf(alpha0) - mesh

    cp_at_zero = beta.ppf(1.0 - rho, 1, n_trials)
    if norm.ppf(cp_at_zero) > target_probit:
        raise ValueError(
            "certificate budget is too small: even zero rejections cannot "
            "satisfy the CP-plus-mesh planning condition"
        )

    lo, hi = 0, n_trials
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cp_upper = 1.0 if mid == n_trials else beta.ppf(
            1.0 - rho, mid + 1, n_trials - mid
        )
        if norm.ppf(cp_upper) <= target_probit:
            lo = mid
        else:
            hi = mid - 1
    x_star = lo
    required_cdf = 1.0 - eta / j

    def root(p: float) -> float:
        return float(binom.cdf(x_star, n_trials, p) - required_cdf)

    if root(alpha0) >= 0.0:
        alpha_plan = alpha0
    else:
        alpha_plan = float(brentq(root, 0.0, alpha0, xtol=1e-14, rtol=1e-13))

    return {
        "k": float(k),
        "M": m,
        "mesh_allowance": mesh,
        "rho": rho,
        "tail_rule": CERTIFICATE_TAIL_RULE,
        "planning_events": j,
        "x_star": int(x_star),
        "alpha_plan": alpha_plan,
        "alpha_target": alpha0,
        "delta_global": delta,
        "delta_cell": delta / d,
        "eta_global": eta,
        "family_size": d,
        "rounds": r,
        "looks": looks,
        "n_points": n_points,
        "trials_per_point": n_trials,
    }


def wald_lower(power: float, trials: int, z: float = 1.96) -> float:
    """Clipped lower Wald endpoint selected in the prespecified workflow."""
    p = float(power)
    n = int(trials)
    if not 0.0 <= p <= 1.0:
        raise ValueError("power must lie in [0, 1]")
    if n <= 0:
        raise ValueError("trials must be positive")
    return max(0.0, p - float(z) * math.sqrt(p * (1.0 - p) / n))


def min_scenario_wald_lower(
    powers: Iterable[float], trials: int, z: float = 1.96
) -> float:
    values = [wald_lower(float(p), trials, z) for p in powers]
    if not values:
        raise ValueError("at least one scenario power is required")
    return min(values)


def wald_margin(power: float, trials: int, z: float = 1.96) -> float:
    """Wald Monte Carlo margin z * sqrt(p(1-p)/n)."""
    p = float(power)
    n = int(trials)
    if not 0.0 <= p <= 1.0:
        raise ValueError("power must lie in [0, 1]")
    if n <= 0:
        raise ValueError("trials must be positive")
    return float(z) * math.sqrt(p * (1.0 - p) / n)


def power_tolerance_threshold(
    power: float, trials: int, target: float, z: float = 1.96
) -> float:
    """Threshold target - z*MCSE of the final power diagnostic (does not affect selection)."""
    return max(0.0, float(target) - wald_margin(power, trials, z))


def power_is_admissible(
    power: float, trials: int, target: float, z: float = 1.96
) -> bool:
    """Return whether p_hat >= target - z*MCSE."""
    return float(power) >= power_tolerance_threshold(power, trials, target, z)


def mcse_lower(power: float, mcse: float, z: float = 1.96) -> float:
    """Clipped lower confidence endpoint from a *supplied* Monte-Carlo SE.

    The AP-test worst-case power ``min_power`` is a functional of an
    estimated critical value (max over per-scenario H0 quantiles) and a min
    over scenario powers, so its Monte-Carlo standard error is NOT binomial
    ``sqrt(p(1-p)/n)``. It is estimated by a two-sample bootstrap (H0 and HA
    samples resampled independently, AP backend ``simulate_stats_robust``). This
    mirrors ``wald_lower`` but takes that estimated ``mcse`` as an argument
    instead of computing a binomial SE from a trial count.
    """
    p = float(power)
    if not 0.0 <= p <= 1.0:
        raise ValueError("power must lie in [0, 1]")
    if float(mcse) < 0.0:
        raise ValueError("mcse must be non-negative")
    return max(0.0, p - float(z) * float(mcse))


# Seed keying. Every Monte Carlo seed is determined by (study, cell, phase,
# stage, location, trial). The functions below fix study, cell and phase. The
# Julia backends add stage, location and trial as bands inside the block and
# assert that the bands fit. Each study owns its own block in every phase, so
# AP and RT, the k = 0 column and the reliability runs never share a seed.
# Phase ranges for at most 9 studies (search_julia = 5e4, ap_certificate = 3e6,
# Julia certificate base = seed * 2e10): search below 2.0e16, certificates in
# [6.0e16, 6.02e16), verification in [1.02e17, 1.2e17). Hyperopt uses its own
# numpy generator.
SEED_STUDIES = {
    "ap_grid": 1,
    "randomization_test_grid": 2,
    "ap_k0": 3,
    "randomization_test_k0": 4,
    "ap_reliability": 5,
}
SEED_MAX_UNIT = 999  # cells or runs per study
assert max(SEED_STUDIES.values()) <= 9, "the phase ranges above hold for at most 9 studies"
AP_SEARCH_SEED_PROTOCOL = "study_keyed_eval_blocks_v2"
AP_SEARCH_EVAL_STRIDE = 1_000_000_000
AP_SEARCH_UNIT_STRIDE = 2_000_000_000_000
SEED_STUDY_STRIDE = (SEED_MAX_UNIT + 1) * AP_SEARCH_UNIT_STRIDE
RANDOMIZATION_TEST_SEED_PROTOCOL = "study_keyed_cell_eval_phase_blocks_v3"
RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE = 1_000_000_000
RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE = 2_000_000_000_000
RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET = 100_000_000_000_000_000


def seed_study_index(study: str) -> int:
    if study not in SEED_STUDIES:
        raise ValueError(f"unknown seed study: {study}")
    return SEED_STUDIES[study]


def seed_unit_index(unit_id: int) -> int:
    unit = int(unit_id)
    if not 1 <= unit <= SEED_MAX_UNIT:
        raise ValueError(f"cell or run id must lie in 1..{SEED_MAX_UNIT}")
    return unit


def ap_search_seed(config: dict[str, Any], study: str, unit_id: int, eval_index: int) -> int:
    """Disjoint seed block for one AP Hyperopt evaluation.

    The Julia AP backend uses offsets below 1e9 within an evaluation
    (trial streams plus per-replicate bootstrap streams). Each run/cell gets
    room for up to 1,999 evaluations without overlap.
    """
    unit = seed_unit_index(unit_id)
    evaluation = int(eval_index)
    if not 1 <= evaluation < AP_SEARCH_UNIT_STRIDE // AP_SEARCH_EVAL_STRIDE:
        raise ValueError("eval_index exceeds the disjoint AP seed block")
    return (
        int(config["seeds"]["search_julia"])
        + seed_study_index(study) * SEED_STUDY_STRIDE
        + unit * AP_SEARCH_UNIT_STRIDE
        + evaluation * AP_SEARCH_EVAL_STRIDE
    )


def randomization_test_search_seed(
    config: dict[str, Any], study: str, cell_id: int, eval_index: int
) -> int:
    """Return a disjoint seed block for one RT Hyperopt evaluation."""
    cell = seed_unit_index(cell_id)
    evaluation = int(eval_index)
    if not 1 <= evaluation < RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE // RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE:
        raise ValueError("eval_index exceeds the disjoint RT seed block")
    return (
        int(config["seeds"]["search_julia"])
        + seed_study_index(study) * SEED_STUDY_STRIDE
        + cell * RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE
        + evaluation * RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE
    )


def randomization_test_verification_seed(config: dict[str, Any], study: str, cell_id: int) -> int:
    """Return an RT verification block separated from the search phase."""
    cell = seed_unit_index(cell_id)
    return (
        int(config["seeds"]["randomization_test_verification"])
        + RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET
        + seed_study_index(study) * SEED_STUDY_STRIDE
        + cell * RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE
    )


def seed_for(config: dict[str, Any], stream: str, study: str, cell_id: int) -> int:
    """Hyperopt (numpy) and certificate seeds: base + study * 1000 + cell."""
    key = seed_study_index(study) * (SEED_MAX_UNIT + 1) + seed_unit_index(cell_id)
    if stream in ("hyperopt", "ap_certificate"):
        return int(config["seeds"][stream]) + key
    raise ValueError(f"unknown seed stream: {stream}")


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
    pd.DataFrame([_json_safe(row) for row in rows]).to_csv(temporary, index=False)
    os.replace(temporary, target)


def load_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    checkpoint = Path(path)
    if not checkpoint.exists():
        return None
    with checkpoint.open(encoding="utf-8") as handle:
        return json.load(handle)


def encode_list_columns(row: dict[str, Any], columns: Iterable[str]) -> dict[str, Any]:
    encoded = dict(row)
    for column in columns:
        value = encoded.get(column)
        if isinstance(value, (list, tuple, np.ndarray)):
            encoded[column] = json.dumps([_json_safe(x) for x in value])
        elif value is None:
            encoded[column] = ""
    return encoded


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_metadata(config: dict[str, Any]) -> dict[str, Any]:
    commit = ""
    julia_version = ""
    try:
        repo = BASE.parents[1]
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass
    try:
        julia_version = subprocess.check_output(
            ["julia", "--version"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        pass
    # Package versions and manifest hashes as resolved for the backends
    # (juliacall uses the venv's Julia project stacked on the default one).
    julia_provenance: dict[str, Any] = {}
    try:
        env = dict(os.environ)
        env.setdefault("JULIA_PROJECT", str(BASE / ".venv" / "julia_env"))
        julia_provenance = json.loads(subprocess.check_output(
            ["julia", "--startup-file=no", str(_FUNCTIONS / "julia_provenance.jl")],
            stderr=subprocess.DEVNULL, text=True, timeout=600, env=env,
        ))
    except Exception as exc:
        julia_provenance = {"error": f"{type(exc).__name__}: {exc}"}
    packages = julia_provenance.get("packages") or {}
    return {
        "schema_version": config["schema_version"],
        "config_path": config["_config_path"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "julia_version": julia_version,
        "platform": platform.platform(),
        "git_commit": commit,
        "config_sha256": file_sha256(config["_config_path"]),
        "julia_provenance": julia_provenance,
        "julia_packages": ";".join(f"{k}={v}" for k, v in sorted(packages.items())),
    }


# Large per-unit records: kept in the checkpoints, but written to their own
# long tables next to the main table instead of into it.
LONG_RECORD_KEYS = ("search_evaluations", "certificate_stage_counts", "certificate_locations")


def evaluation_record(eval_id: int, candidate: dict[str, Any]) -> dict[str, Any]:
    """One Hyperopt evaluation for the search_evaluations record."""
    return {
        "eval": int(eval_id),
        "seed": int(candidate["seed"]),
        "mu_prior_tuned": float(candidate["mu"]),
        "N_init": int(2 * round(float(candidate["N_raw"]) / 2.0)),
        "tp": float(candidate["tp"]),
        "avg_ens": candidate.get("avg_ens"),
        "min_power": candidate.get("min_power"),
    }


def write_result_tables(
    latest: Path,
    rows: list[dict[str, Any]],
    id_key: str,
    list_columns: Iterable[str],
    extra_columns: dict[str, Any],
) -> None:
    """Main table (one row per cell or run, with `extra_columns`), plus
    <stem>_evaluations.csv (one row per Hyperopt evaluation) and, for AP
    certificates, <stem>_certificate_stages.csv (one row per stage and
    location: tested threshold, stage CERT, location, exceedances, trials).
    Each table also gets a timestamped copy."""
    rows = sorted(rows, key=lambda r: int(r[id_key]))
    main = [
        encode_list_columns(
            {**{k: v for k, v in r.items() if k not in LONG_RECORD_KEYS}, **extra_columns},
            list_columns,
        )
        for r in rows
    ]
    evaluations = [
        {id_key: r[id_key], **e} for r in rows for e in (r.get("search_evaluations") or [])
    ]
    stages = []
    for r in rows:
        for s, counts in enumerate(r.get("certificate_stage_counts") or [], start=1):
            for i, (u, x) in enumerate(zip(r["certificate_locations"], counts), start=1):
                stages.append({
                    id_key: r[id_key], "stage": s,
                    "tested_crit": r["certificate_tested_crits"][s - 1],
                    "stage_CERT": r["certificate_stage_certs"][s - 1],
                    "location_index": i, "location": u, "exceedances": int(x),
                    "trials": int(r["certificate_trials_per_point"]),
                })
    stamp = timestamp()
    for suffix, table in (("", main), ("_evaluations", evaluations), ("_certificate_stages", stages)):
        if suffix and not table:
            continue
        path = Path(latest).with_name(f"{Path(latest).stem}{suffix}{Path(latest).suffix}")
        atomic_write_csv(path, table)
        atomic_write_csv(path.with_name(f"{path.stem}_{stamp}{path.suffix}"), table)


def source_hashes(paths: Iterable[str | os.PathLike[str]]) -> dict[str, str]:
    """sha256 of the backend and helper files of a phase, for checkpoint signatures."""
    return {Path(path).name: file_sha256(path) for path in paths}


def fingerprint(payload: Any) -> str:
    raw = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def run_process_groups(
    worker: Any,
    items: list[Any],
    worker_args: tuple[Any, ...],
    n_parallel: int,
) -> list[Any]:
    """Run one long-lived worker process per interleaved item group."""
    if not items:
        return []
    ctx = mp.get_context("spawn")
    width = max(1, min(int(n_parallel), len(items)))
    groups = [items[i::width] for i in range(width)]
    result_queue = ctx.Queue()
    processes = [
        ctx.Process(target=worker, args=(group, *worker_args, result_queue))
        for group in groups
        if group
    ]
    for process in processes:
        process.start()
    results: list[Any] = []
    while len(results) < len(items):
        try:
            results.append(result_queue.get(timeout=5))
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break
    for process in processes:
        process.join()
    failures = [process.exitcode for process in processes if process.exitcode != 0]
    if failures or len(results) != len(items):
        raise RuntimeError(
            f"worker failure: exit_codes={failures}, received={len(results)}/{len(items)}"
        )
    return results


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
