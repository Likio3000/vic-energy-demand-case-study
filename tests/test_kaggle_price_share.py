import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import train_kaggle_benchmarks
from scripts.build_features import build_kaggle_daily


class NegativePriceShareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.csv = Path(temp.name) / "daily.csv"
        self.daily = pd.DataFrame({
            "date": pd.date_range("2025-02-01", periods=4),
            "demand": 100, "RRP": [40, 25, -20, 40],
            "demand_pos_RRP": [100, 75, 0, 100], "RRP_positive": [40, 40, 0, 40],
            "demand_neg_RRP": [0, 25, 100, 0], "RRP_negative": [0, -20, -20, 0],
            "frac_at_neg_RRP": [0.0, 0.25, 1.0, None],
            "min_temperature": 12, "max_temperature": 20, "rainfall": 0,
            "solar_exposure": 10, "school_day": "N", "holiday": "N",
        })

    def test_boundaries_fraction_and_missing_are_preserved(self):
        self.daily.to_csv(self.csv, index=False)
        built = build_kaggle_daily(self.csv)
        pd.testing.assert_series_equal(built["frac_at_neg_RRP"], self.daily["frac_at_neg_RRP"])

    def test_csv_rejects_out_of_range_or_unparseable_share(self):
        for value in (25, -0.01, 1.01, float("inf"), "25%"):
            with self.subTest(value=value):
                rows = self.daily.assign(frac_at_neg_RRP=[0, value, 1, None])
                rows.to_csv(self.csv, index=False)
                with self.assertRaisesRegex(ValueError, "frac_at_neg_RRP.*2025-02-02"):
                    build_kaggle_daily(self.csv)

    def test_benchmark_rejects_percent_units_in_prebuilt_features(self):
        self.daily.to_csv(self.csv, index=False)
        features = build_kaggle_daily(self.csv)
        features.loc[1, "frac_at_neg_RRP"] = 25
        report = self.csv.with_name("metrics.json")
        report.write_text('{"previous": true}')
        args = ["benchmark", "--out", str(report)]
        with patch.object(pd, "read_parquet", return_value=features), patch("sys.argv", args):
            with self.assertRaisesRegex(ValueError, "frac_at_neg_RRP.*2025-02-02"):
                train_kaggle_benchmarks.main()
        self.assertEqual(report.read_text(), '{"previous": true}')
