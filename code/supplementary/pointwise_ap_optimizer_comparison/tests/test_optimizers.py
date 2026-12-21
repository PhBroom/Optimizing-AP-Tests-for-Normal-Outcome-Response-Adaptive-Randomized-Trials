from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "functions"))

from optimizers import run_optimizer, select_candidate  # noqa: E402
from workflow import Budget  # noqa: E402


class OptimizerContractTests(unittest.TestCase):
    def evaluate(self, point: np.ndarray, eval_index: int, phase: str) -> dict:
        p_star = float(np.mean(point))
        power = 0.75 + 0.1 * float(point[0])
        feasible = power >= 0.8
        loss = -p_star + 1000.0 * max(0.0, 0.8 - power)
        return {
            "eval_index": eval_index,
            "phase": phase,
            "p_star": p_star,
            "avg_ens": 140.0 * p_star,
            "power": power,
            "feasible": feasible,
            "loss": loss,
            "target": -loss,
            "crashed": False,
        }

    def test_all_methods_honor_identical_budget_contract(self) -> None:
        budget = Budget("test", initial_evals=2, followup_evals=3)
        for method in (
            "hyperopt_tpe",
            "random_search",
            "latin_hypercube",
            "gp_ucb",
        ):
            with self.subTest(method=method):
                rows = run_optimizer(
                    method,
                    budget,
                    self.evaluate,
                    algorithm_seed=12345,
                )
                self.assertEqual(len(rows), 5)
                self.assertEqual([row["eval_index"] for row in rows], list(range(1, 6)))
                self.assertEqual([row["phase"] for row in rows[:2]], ["initial"] * 2)
                self.assertEqual([row["phase"] for row in rows[2:]], ["followup"] * 3)

    def test_candidate_selection_prioritizes_raw_feasibility_then_pstar(self) -> None:
        records = [
            {"p_star": 0.90, "power": 0.79, "feasible": False, "crashed": False},
            {"p_star": 0.70, "power": 0.81, "feasible": True, "crashed": False},
            {"p_star": 0.75, "power": 0.82, "feasible": True, "crashed": False},
        ]
        selected, found = select_candidate(records)
        self.assertTrue(found)
        self.assertEqual(selected["p_star"], 0.75)

    def test_infeasible_fallback_is_retained_for_diagnostics(self) -> None:
        records = [
            {"p_star": 0.90, "power": 0.79, "feasible": False, "crashed": False},
            {"p_star": 0.80, "power": 0.795, "feasible": False, "crashed": False},
        ]
        selected, found = select_candidate(records)
        self.assertFalse(found)
        self.assertEqual(selected["power"], 0.795)


if __name__ == "__main__":
    unittest.main()
