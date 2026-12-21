"""Regression tests for the agreed Monte Carlo power tolerance rule."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "functions"))

from workflow_common import (  # noqa: E402
    power_is_admissible,
    power_tolerance_threshold,
    wald_margin,
)


class PowerAdmissibilityTests(unittest.TestCase):
    def test_threshold_is_target_minus_wald_margin(self) -> None:
        power = 0.799
        trials = 80_000
        target = 0.8
        margin = 1.96 * math.sqrt(power * (1.0 - power) / trials)
        self.assertAlmostEqual(wald_margin(power, trials), margin)
        self.assertAlmostEqual(
            power_tolerance_threshold(power, trials, target),
            target - margin,
        )

    def test_borderline_power_is_admissible_under_tolerance_rule(self) -> None:
        self.assertTrue(power_is_admissible(0.799, 80_000, 0.8))

    def test_power_below_tolerance_threshold_is_not_admissible(self) -> None:
        self.assertFalse(power_is_admissible(0.79, 80_000, 0.8))

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wald_margin(-0.1, 80_000)
        with self.assertRaises(ValueError):
            wald_margin(0.8, 0)


if __name__ == "__main__":
    unittest.main()
