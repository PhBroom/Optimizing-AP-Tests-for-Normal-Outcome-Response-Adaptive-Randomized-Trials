#!/usr/bin/env python3
"""Write the deterministic production task manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "functions"))

from workflow import atomic_write_csv, load_config, production_tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(BASE_DIR / "production_config.json"))
    parser.add_argument("--out", default=str(BASE_DIR / "results" / "generated" / "task_manifest.csv"))
    args = parser.parse_args()
    config = load_config(args.config)
    rows = [
        {
            "task_index": task.task_index,
            "run_key": task.run_key,
            "method": task.method,
            "budget_id": task.budget.id,
            "initial_evals": task.budget.initial_evals,
            "followup_evals": task.budget.followup_evals,
            "total_evals": task.budget.total_evals,
            "run_id": task.run_id,
        }
        for task in production_tasks(config)
    ]
    atomic_write_csv(args.out, rows)
    print(f"Wrote {len(rows)} tasks to {args.out}")


if __name__ == "__main__":
    main()
