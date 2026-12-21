"""Integrated smoke runs of the five Optimization drivers with
Distributed workers in the production process/worker splits.

`config` writes a small configuration (production structure, small budgets)
to results/generated/smoke_drivers/smoke_config.json. `summary` reads the
tables the drivers wrote there and prints rows, statuses and side tables,
failing on missing outputs or pipeline errors. The SLURM script
tests/slurm_smoke_drivers.sh runs config, the drivers and summary.

Run from code/Optimization: .venv/bin/python -B tests/smoke_drivers.py config|summary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

OPT = Path(__file__).resolve().parents[1]
OUT = OPT / "results" / "generated" / "smoke_drivers"
MAX_EVALS = 20
POWER_TARGET = 0.5
AP_SCREEN = 5_000
CERT = dict(n_points=60, looks=3, trials_per_point=20_000, pilot_trials=2_000, diagnostic_trials=5_000)
RT_SEARCH, RT_VERIFY, RT_B = 200, 1_000, 199
TABLES = {  # driver: (main table, expected rows)
    "hyperopt_grid_ap": ("ap.csv", 6),
    "hyperopt_k0_ap": ("ap_k0.csv", 9),
    "ess_variability_ap": ("reliability.csv", 10),
    "hyperopt_grid_randomization_test": ("rt.csv", 6),
    "hyperopt_k0_randomization_test": ("rt_k0.csv", 9),
}


def write_config() -> None:
    cfg = json.loads((OPT / "production_config.json").read_text())
    cfg["design"].update(max_evals=MAX_EVALS, power_target=POWER_TARGET)
    cfg["ap"]["screen_trials"] = AP_SCREEN
    cfg["ap"]["certificate"].update(CERT)
    cfg["randomization_test"].update(search_trials=RT_SEARCH, verification_trials=RT_VERIFY,
                                     randomizations=RT_B)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("wrote", OUT / "smoke_config.json")


def summary() -> None:
    problems = []
    for driver, (name, expected) in TABLES.items():
        path = OUT / name
        if not path.exists():
            problems.append(f"{driver}: {name} missing")
            continue
        rows = pd.read_csv(path)
        statuses = rows["pipeline_status"].value_counts().to_dict()
        evaluations = OUT / name.replace(".csv", "_evaluations.csv")
        n_eval = len(pd.read_csv(evaluations)) if evaluations.exists() else 0
        stages = OUT / name.replace(".csv", "_certificate_stages.csv")
        n_stage = len(pd.read_csv(stages)) if stages.exists() else 0
        print(f"{driver}: {len(rows)} rows, statuses {statuses}, {n_eval} evaluations, {n_stage} stage rows")
        if len(rows) != expected:
            problems.append(f"{driver}: {len(rows)} rows, expected {expected}")
        if any(str(s).endswith("_error") for s in statuses):
            problems.append(f"{driver}: pipeline errors {statuses}")
        if n_eval != expected * MAX_EVALS:
            problems.append(f"{driver}: {n_eval} evaluations, expected {expected * MAX_EVALS}")
    for line in problems:
        print("PROBLEM", line)
    print("DRIVER SMOKE", "FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    {"config": write_config, "summary": summary}[sys.argv[1]]()
