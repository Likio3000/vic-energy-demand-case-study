"""Daily Kaggle input checks for feature building and benchmark training."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import train_kaggle_benchmarks
from scripts.build_features import build_kaggle_daily


class KaggleDailyDateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "daily.csv"
        self.daily = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=8),
            "demand": range(100, 801, 100), "RRP": 50,
            "demand_pos_RRP": range(100, 801, 100), "RRP_positive": 50,
            "demand_neg_RRP": 0, "RRP_negative": 0, "frac_at_neg_RRP": 0,
            "min_temperature": 10, "max_temperature": 20, "solar_exposure": 12,
            "rainfall": 0, "school_day": "Y", "holiday": "N",
        })

    def test_csv_rejects_inverted_temperatures_and_names_the_day(self):
        self.daily.loc[7, ["min_temperature", "max_temperature"]] = [31, 12]
        self.daily.iloc[::-1].to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "min_temperature exceeds max_temperature on 2025-01-08"):
            build_kaggle_daily(self.source)

    def test_benchmark_rejects_inverted_temperatures_in_prebuilt_features(self):
        self.daily.to_csv(self.source, index=False)
        features = build_kaggle_daily(self.source)
        features.loc[7, ["min_temperature", "max_temperature"]] = [-2, -5]
        out = self.source.with_suffix(".json")
        with patch.object(pd, "read_parquet", return_value=features), patch(
            "sys.argv", ["benchmark", "--out", str(out)]
        ):
            with self.assertRaisesRegex(ValueError, "min_temperature exceeds max_temperature on 2025-01-08"):
                train_kaggle_benchmarks.main()
        self.assertFalse(out.exists())

    def test_equal_negative_and_missing_temperatures_pass_through(self):
        self.daily.loc[0, ["min_temperature", "max_temperature"]] = [-5, -2]
        self.daily.loc[1, "min_temperature"] = 20
        self.daily.loc[2, "max_temperature"] = float("nan")
        self.daily.loc[3, "min_temperature"] = float("nan")
        self.daily.to_csv(self.source, index=False)
        cols = ["min_temperature", "max_temperature"]
        pd.testing.assert_frame_equal(build_kaggle_daily(self.source)[cols], self.daily[cols])

    def test_unique_unsorted_days_keep_their_rolling_mean(self):
        self.daily.iloc[::-1].to_csv(self.source, index=False)
        features = build_kaggle_daily(self.source)
        self.assertEqual(features["date"].tolist(), self.daily["date"].tolist())
        self.assertEqual(features.iloc[-1]["demand_roll_mean_7"], 500)

    def test_csv_rejects_replayed_and_conflicting_readings(self):
        for demand in (700, 7000):
            with self.subTest(demand=demand):
                repeated = self.daily.iloc[[6]].assign(demand=demand)
                pd.concat([self.daily, repeated]).to_csv(self.source, index=False)
                with self.assertRaisesRegex(ValueError, "Duplicate Kaggle daily date: 2025-01-07"):
                    build_kaggle_daily(self.source)

    def test_benchmark_checks_calendar_day_in_prebuilt_features(self):
        repeated = self.daily.iloc[[6]].assign(date=pd.Timestamp("2025-01-07 12:00"))
        features = pd.concat([self.daily, repeated], ignore_index=True)
        with patch.object(pd, "read_parquet", return_value=features), patch("sys.argv", ["benchmark"]):
            with self.assertRaisesRegex(ValueError, "Duplicate Kaggle daily date: 2025-01-07"):
                train_kaggle_benchmarks.main()
