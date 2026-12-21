#!/usr/bin/env python3
"""Regression tests for collision-free, study-keyed Monte Carlo seed blocks."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

OPTIMIZATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPTIMIZATION_DIR / "functions"))
from workflow_common import (  # noqa: E402
    RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE,
    RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE,
    RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET,
    SEED_MAX_UNIT,
    SEED_STUDIES,
    ap_search_seed,
    load_config,
    randomization_test_search_seed,
    randomization_test_verification_seed,
    seed_for,
)

STUDY = "randomization_test_grid"

RANDOMIZATION_TEST_BACKEND_MIN_OFFSET = 11_000_001
RANDOMIZATION_TEST_BACKEND_MAX_FIXED_OFFSET = 23_000_000

def consumed_interval(base_seed: int, num_trials: int) -> tuple[int, int]:
    return (base_seed + RANDOMIZATION_TEST_BACKEND_MIN_OFFSET,
            base_seed + RANDOMIZATION_TEST_BACKEND_MAX_FIXED_OFFSET + num_trials)

def disjoint(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[1] < right[0] or right[1] < left[0]

class RandomizationTestSeedBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(OPTIMIZATION_DIR / "production_config.json")

    def test_stride_has_backend_safety_margin(self) -> None:
        interval = consumed_interval(0, 50_000)
        self.assertLess(interval[1] - interval[0] + 1, RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE)
        self.assertEqual(RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE % RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE, 0)

    def test_search_evaluations_and_cells_are_disjoint(self) -> None:
        for cell in (1, 45, 90):
            a = consumed_interval(randomization_test_search_seed(self.config, STUDY, cell, 1), 5_000)
            b = consumed_interval(randomization_test_search_seed(self.config, STUDY, cell, 2), 5_000)
            self.assertTrue(disjoint(a, b))
        for cell in (1, 44, 89):
            a = consumed_interval(randomization_test_search_seed(self.config, STUDY, cell, 500), 5_000)
            b = consumed_interval(randomization_test_search_seed(self.config, STUDY, cell + 1, 1), 5_000)
            self.assertTrue(disjoint(a, b))

    def test_verification_cells_and_phases_are_disjoint(self) -> None:
        for cell in (1, 44, 89):
            a = consumed_interval(randomization_test_verification_seed(self.config, STUDY, cell), 50_000)
            b = consumed_interval(randomization_test_verification_seed(self.config, STUDY, cell + 1), 50_000)
            self.assertTrue(disjoint(a, b))
        search = consumed_interval(randomization_test_search_seed(self.config, STUDY, 90, 500), 5_000)
        verify = consumed_interval(randomization_test_verification_seed(self.config, STUDY, 1), 50_000)
        self.assertTrue(disjoint(search, verify))
        self.assertGreater(RANDOMIZATION_TEST_VERIFICATION_PHASE_OFFSET, search[1])

    def test_studies_and_tests_never_share_a_block(self) -> None:
        # Whole evaluation blocks (1e9 seeds), stricter than the backend bands.
        def block(base_seed: int) -> tuple[int, int]:
            return (base_seed, base_seed + RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE - 1)
        blocks = []
        for study in SEED_STUDIES:
            for cell in (1, 50, SEED_MAX_UNIT):
                for evaluation in (1, 500):
                    blocks.append(block(ap_search_seed(self.config, study, cell, evaluation)))
                    blocks.append(block(randomization_test_search_seed(self.config, study, cell, evaluation)))
                blocks.append(block(randomization_test_verification_seed(self.config, study, cell)))
        # Julia certificate blocks: seed * CERT_SEED_STRIDE (2e10 seeds each).
        cert_stride = 40_000 * 500_000
        for study in SEED_STUDIES:
            for cell in (1, 50, SEED_MAX_UNIT):
                base = seed_for(self.config, "ap_certificate", study, cell) * cert_stride
                blocks.append((base, base + cert_stride - 1))
        # AP and RT search share the formula, so equal (study, cell, eval) give
        # the same block, distinct keys must give disjoint blocks.
        unique = sorted(set(blocks))
        for left, right in zip(unique, unique[1:]):
            self.assertTrue(disjoint(left, right))
        self.assertNotEqual(ap_search_seed(self.config, "ap_grid", 1, 1),
                            randomization_test_search_seed(self.config, "randomization_test_grid", 1, 1))
        self.assertNotEqual(ap_search_seed(self.config, "ap_grid", 1, 1),
                            ap_search_seed(self.config, "ap_reliability", 1, 1))
        keys = {seed_for(self.config, stream, study, cell)
                for stream in ("hyperopt", "ap_certificate")
                for study in SEED_STUDIES for cell in (1, 50, SEED_MAX_UNIT)}
        self.assertEqual(len(keys), 2 * len(SEED_STUDIES) * 3)
        self.assertLess(unique[-1][1], 2**63 - 1)

    def test_invalid_indexes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            randomization_test_search_seed(self.config, STUDY, 0, 1)
        with self.assertRaises(ValueError):
            randomization_test_search_seed(self.config, STUDY, 1, 0)
        with self.assertRaises(ValueError):
            randomization_test_search_seed(self.config, STUDY, 1,
                           RANDOMIZATION_TEST_SEARCH_UNIT_STRIDE // RANDOMIZATION_TEST_SEARCH_EVAL_STRIDE)
        with self.assertRaises(ValueError):
            randomization_test_verification_seed(self.config, STUDY, 0)
        with self.assertRaises(ValueError):
            randomization_test_search_seed(self.config, STUDY, SEED_MAX_UNIT + 1, 1)
        with self.assertRaises(ValueError):
            randomization_test_search_seed(self.config, "unknown_study", 1, 1)
        with self.assertRaises(ValueError):
            seed_for(self.config, "search_julia", STUDY, 1)

if __name__ == "__main__":
    unittest.main()
