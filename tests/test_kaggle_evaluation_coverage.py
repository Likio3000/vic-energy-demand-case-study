"""Check which daily forecasts count towards demand test MAE."""
import unittest

import pandas as pd
from sklearn.dummy import DummyRegressor

from scripts import train_kaggle_benchmarks as benchmark
from scripts.build_features import add_lag_and_rolling_features


class DemandCoverageTests(unittest.TestCase):
    def test_baseline_and_model_score_the_same_eligible_days(self):
        dates = pd.date_range("2025-01-01", "2025-05-20").drop("2025-05-10")
        daily = pd.DataFrame({"date": dates, "demand": 100, "RRP": 50, "rainfall": 0.0})
        daily.loc[daily.date == "2025-05-14", "rainfall"] = float("nan")
        daily.loc[daily.date == "2025-05-14", "demand"] = 126
        daily.loc[daily.date == "2025-05-15", "demand"] = 360

        frame = add_lag_and_rolling_features(daily, ["demand", "RRP"])
        frame["next_day_demand"] = benchmark.next_day_series(frame, "demand")
        frame, dropped = benchmark.drop_lag_warmup_rows(frame)
        self.assertEqual((len(daily), dropped, len(frame)), (139, 7, 132))

        report = benchmark.train_regression_task(
            frame,
            target_col="next_day_demand",
            baseline_col="demand_lag_1",
            feature_cols=["demand_lag_1", "rainfall"],
            model_dict={"training_mean": DummyRegressor(strategy="mean")},
        )
        # May 9 and 20 have no next-day target. May 14 lacks a predictor.
        self.assertEqual(report["rows_used"], 129)
        self.assertEqual(report["train_rows"], 77)
        self.assertEqual(report["validation_rows"], 26)
        self.assertEqual(report["test_rows"], 26)
        self.assertEqual(report["split"]["test_start"], "2025-04-21")
        self.assertEqual(report["split"]["test_end"], "2025-05-19")

        # The mean (100) misses only the May 13 forecast for May 14 (126).
        # Both skip the forecast for May 15 (360) issued on May 14. The lag
        # baseline also misses on May 15 and 16 when it predicts 126 and 360.
        self.assertAlmostEqual(report["best_mae"], 26 / 26)
        self.assertAlmostEqual(report["baseline_mae"], (26 + 26 + 260) / 26)
