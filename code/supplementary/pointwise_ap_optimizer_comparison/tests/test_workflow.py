from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "functions"))

from workflow import (  # noqa: E402
    algorithm_seed,
    config_signature,
    config_signature_is_compatible,
    final_recheck_seed,
    load_config,
    production_tasks,
    simulation_seed,
    unit_to_params,
)


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(BASE_DIR / "production_config.json")
        cls.tasks = production_tasks(cls.config)

    def test_production_factorial_has_1200_unique_tasks(self) -> None:
        self.assertEqual(len(self.tasks), 4 * 3 * 100)
        self.assertEqual(len({task.run_key for task in self.tasks}), 1200)
        counts = Counter((task.method, task.budget.total_evals) for task in self.tasks)
        self.assertEqual(set(counts.values()), {100})

    def test_unit_mapping_respects_bounds_and_even_initial_size(self) -> None:
        low = unit_to_params([0.0, 0.0, 0.0], self.config)
        high = unit_to_params([1.0, 1.0, 1.0], self.config)
        self.assertEqual(low, {"m0": -4.0, "N_init": 4, "c": 0.01})
        self.assertEqual(high, {"m0": 4.0, "N_init": 100, "c": 4.0})
        for index in range(101):
            params = unit_to_params([0.5, index / 100, 0.5], self.config)
            self.assertEqual(params["N_init"] % 2, 0)
            self.assertGreaterEqual(params["N_init"], 4)
            self.assertLessEqual(params["N_init"], 100)

    def test_seed_streams_are_reproducible_and_stage_separated(self) -> None:
        task = self.tasks[0]
        self.assertEqual(algorithm_seed(self.config, task), algorithm_seed(self.config, task))
        self.assertNotEqual(simulation_seed(self.config, task, 1), simulation_seed(self.config, task, 2))
        self.assertNotEqual(final_recheck_seed(self.config, task), simulation_seed(self.config, task, 1))

    def test_simulation_streams_are_paired_across_methods(self) -> None:
        reference = next(
            task
            for task in self.tasks
            if task.method == "hyperopt_tpe" and task.budget.total_evals == 100 and task.run_id == 7
        )
        comparison = next(
            task
            for task in self.tasks
            if task.method == "gp_ucb" and task.budget.total_evals == 100 and task.run_id == 7
        )
        self.assertEqual(
            simulation_seed(self.config, reference, 12),
            simulation_seed(self.config, comparison, 12),
        )
        self.assertEqual(
            final_recheck_seed(self.config, reference),
            final_recheck_seed(self.config, comparison),
        )
        self.assertNotEqual(
            algorithm_seed(self.config, reference),
            algorithm_seed(self.config, comparison),
        )

    def test_runtime_only_config_path_does_not_change_signature(self) -> None:
        with_path = config_signature(self.config)
        copy = {key: value for key, value in self.config.items() if key != "_config_path"}
        self.assertEqual(with_path, config_signature(copy))

    def test_parallel_layout_does_not_change_study_signature(self) -> None:
        changed = dict(self.config)
        changed["parallel"] = {"processes": 1, "julia_workers_per_process": 1}
        self.assertEqual(config_signature(self.config), config_signature(changed))

    def test_declared_legacy_signature_is_resume_compatible(self) -> None:
        legacy = self.config["resume_compatible_config_signatures"][0]
        self.assertTrue(config_signature_is_compatible(self.config, legacy))


if __name__ == "__main__":
    unittest.main()
