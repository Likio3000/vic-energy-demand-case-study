"""Benchmark targets must follow calendar dates even when Parquet rows arrive out of order."""
import unittest
import warnings
from unittest.mock import patch

import pandas as pd

from scripts import train_kaggle_benchmarks as benchmark


class StopBeforeTraining(Exception):
    """Inspect the prepared targets without fitting models or writing a report."""


class KaggleTargetOrderTests(unittest.TestCase):
    def test_shuffled_features_keep_next_day_targets_across_leap_day(self):
        days = pd.date_range("2024-02-28", "2024-03-02")
        features = pd.DataFrame({
            "date": days,
            "demand": [110.0, 120.0, 95.0, 105.0],
            "RRP": [40.0, 100.0, -5.0, 140.0],
        })
        # All four observations have already passed the lag warm-up period.
        for measure in ("demand", "RRP"):
            for suffix in ("lag_1", "lag_7", "roll_mean_7"):
                features[f"{measure}_{suffix}"] = 1.0

        # No adjacent rows in file order are consecutive days.
        shuffled = features.iloc[[2, 0, 3, 1]].reset_index(drop=True)
        with warnings.catch_warnings(), patch("sys.argv", ["benchmark"]), patch.object(
            pd, "read_parquet", return_value=shuffled
        ), patch.object(benchmark, "train_regression_task", side_effect=StopBeforeTraining) as train:
            with self.assertRaises(StopBeforeTraining):
                benchmark.main()

        expected = pd.DataFrame({
            "next_day_demand": [120.0, 95.0, 105.0, float("nan")],
            "next_day_RRP": [100.0, -5.0, 140.0, float("nan")],
            "next_day_high_price": pd.array([1, 0, 1, pd.NA], dtype="Int64"),
        }, index=days.rename("date"))
        actual = train.call_args.args[0].set_index("date")[expected.columns]
        pd.testing.assert_frame_equal(actual.sort_index(), expected, check_freq=False)
