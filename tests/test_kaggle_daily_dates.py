"""One observation per calendar day in the Kaggle feature and benchmark inputs."""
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

    def test_unique_unsorted_days_keep_their_rolling_mean(self):
        self.daily.iloc[::-1].to_csv(self.source, index=False)
        features = build_kaggle_daily(self.source)
        self.assertEqual(features["date"].tolist(), self.daily["date"].tolist())
        self.assertEqual(features.iloc[-1]["demand_roll_mean_7"], 500)

    def test_csv_rejects_one_undated_observation(self):
        self.daily.loc[3, "date"] = pd.NaT
        self.daily.to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Missing Kaggle daily date"):
            build_kaggle_daily(self.source)

    def test_csv_allows_a_day_with_no_observation(self):
        observed = self.daily.drop(index=3)
        observed.to_csv(self.source, index=False)
        features = build_kaggle_daily(self.source)
        self.assertEqual(features["date"].tolist(), observed["date"].tolist())

    def test_benchmark_rejects_one_undated_observation_before_labeling(self):
        features = self.daily.copy()
        features.loc[3, "date"] = pd.NaT
        with patch.object(pd, "read_parquet", return_value=features), patch("sys.argv", ["benchmark"]):
            with patch.object(
                train_kaggle_benchmarks, "next_day_series",
                side_effect=AssertionError("Undated row reached target construction"),
            ):
                with self.assertRaisesRegex(ValueError, "Missing Kaggle daily date"):
                    train_kaggle_benchmarks.main()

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
