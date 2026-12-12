"""Kaggle daily input schema and calendar-day checks."""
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

    def test_duplicate_required_headers_fail_before_feature_selection(self):
        for name, other in (("demand", 9000), ("RRP", -10), ("date", "2024-01-01")):
            with self.subTest(column=name):
                data = self.daily.copy()
                data.insert(0, name, other, allow_duplicates=True)
                data.to_csv(self.source, index=False)
                with self.assertRaisesRegex(ValueError, f"Duplicate Kaggle CSV column: {name}"):
                    build_kaggle_daily(self.source)

    def test_missing_required_header_names_the_column(self):
        self.daily.rename(columns={"RRP": "price"}).to_csv(self.source, index=False)
        with self.assertRaisesRegex(ValueError, "Missing Kaggle CSV column: RRP"):
            build_kaggle_daily(self.source)

    def test_extra_columns_and_reordered_headers_preserve_features(self):
        self.daily.to_csv(self.source, index=False)
        expected = build_kaggle_daily(self.source)
        data = self.daily.iloc[:, ::-1].copy()
        data["demand.1"] = 9000
        data["note,source"] = "synthetic"
        data.to_csv(self.source, index=False, encoding="utf-8-sig")
        pd.testing.assert_frame_equal(build_kaggle_daily(self.source), expected)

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
