"""Check the public summary against known test errors from a constant predictor."""
import unittest

import pandas as pd
from sklearn.dummy import DummyRegressor

from scripts.train_kaggle_benchmarks import build_findings, train_regression_task


class KaggleMaeFindingsTests(unittest.TestCase):
    def test_comparison_uses_the_direction_of_the_error(self):
        frame = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=120),
            "actual": 100.0,
            "feature": 1,
        })
        for baseline, prediction, expected in (
            (102, 101, "improving 50.00%"),
            (102, 103, "50.00% higher than the lag baseline"),
            (102, 102, "matching the lag baseline"),
            (100, 103, "percentage change is undefined"),
            (100, 100, "matching the lag baseline"),
            (102, 102.00001, "less than 0.01% higher"),
            (102, 101.99999, "improving less than 0.01%"),
        ):
            with self.subTest(baseline=baseline, prediction=prediction):
                result = train_regression_task(
                    frame.assign(baseline=baseline), "actual", "baseline", ["feature"],
                    {"constant": DummyRegressor(strategy="constant", constant=prediction)},
                )
                self.assertAlmostEqual(result["baseline_mae"], abs(100 - baseline))
                self.assertAlmostEqual(result["best_mae"], abs(100 - prediction))
                tasks = {
                    "demand_next_day": result,
                    "rrp_next_day": result,
                    "high_price_next_day": {"error": "skipped"},
                }
                findings = build_findings({"tasks": tasks})
                for label in ("Demand forecast", "Price forecast"):
                    line = next(text for text in findings if text.startswith(label))
                    self.assertIn(expected, line)
                    if result["best_mae"] >= result["baseline_mae"]:
                        self.assertNotIn("improving", line)
