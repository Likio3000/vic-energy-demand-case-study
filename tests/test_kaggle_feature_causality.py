"""A correction to one daily reading must not leak into earlier forecasts."""
import tempfile
import unittest
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

from scripts.build_features import build_kaggle_daily


class KaggleFeatureCausalityTests(unittest.TestCase):
    def test_daily_correction_only_reaches_features_when_available(self):
        days = pd.date_range("2025-01-01", periods=16)
        daily = pd.DataFrame({
            "date": days,
            "demand": range(100, 116), "RRP": range(70, 54, -1),
            "demand_neg_RRP": 0, "RRP_negative": 0, "frac_at_neg_RRP": 0,
            "min_temperature": 10, "max_temperature": 20, "solar_exposure": 12,
            "rainfall": 0, "school_day": "Y", "holiday": "N",
        })

        def build(frame, path):
            positive = frame.assign(demand_pos_RRP=frame["demand"], RRP_positive=frame["RRP"])
            positive.to_csv(path, index=False)
            return build_kaggle_daily(path).set_index("date")

        corrected = daily.copy()
        corrected.loc[corrected["date"] == "2025-01-09", ["demand", "RRP"]] = [200, 15]
        with tempfile.TemporaryDirectory() as directory:
            original = build(daily, Path(directory) / "original.csv")
            revised = build(corrected, Path(directory) / "revised.csv")

        # The first eight days include a fully populated seven-day lag.
        pd.testing.assert_frame_equal(
            original.loc[days[:8]], revised.loc[days[:8]], check_exact=True
        )

        # The reading enters the trailing window on Jan 9 and leaves on Jan 16.
        windows = [("2025-01-03", "2025-01-09"),
                   ("2025-01-09", "2025-01-15"),
                   ("2025-01-10", "2025-01-16")]
        for column in ("demand", "RRP"):
            with self.subTest(column=column):
                readings = corrected.set_index("date")[column]
                value = readings.at["2025-01-09"]
                self.assertEqual(revised.at["2025-01-10", f"{column}_lag_1"], value)
                self.assertEqual(revised.at["2025-01-16", f"{column}_lag_7"], value)

                for start, end in windows:
                    window = readings.loc[start:end].tolist()
                    self.assertAlmostEqual(revised.at[end, f"{column}_roll_mean_7"], mean(window))
                    self.assertAlmostEqual(revised.at[end, f"{column}_roll_std_7"], stdev(window))
