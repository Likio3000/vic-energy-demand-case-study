import csv
import tempfile
import unittest
from pathlib import Path

from scripts.build_features import build_kaggle_daily


class KaggleCalendarFlagTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "daily.csv"

    def write_csv(self, flags, holiday_header="holiday"):
        readings = {
            "demand": 100, "RRP": 50, "demand_pos_RRP": 100, "RRP_positive": 50,
            "demand_neg_RRP": 0, "RRP_negative": 0, "frac_at_neg_RRP": 0,
            "min_temperature": 12, "max_temperature": 24, "solar_exposure": 18,
            "rainfall": "",
        }
        with self.source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ["date", *readings, "school_day", holiday_header])
            writer.writeheader()
            for day, (school, holiday) in enumerate(flags, start=1):
                writer.writerow({
                    "date": f"2025-01-{day:02d}", **readings,
                    "school_day": school, holiday_header: holiday,
                })

    def test_known_flags_are_binary_and_weather_can_still_be_missing(self):
        self.write_csv([("Y", "N"), (" n ", " y ")])
        features = build_kaggle_daily(self.source)
        self.assertEqual(features["school_day"].tolist(), [1, 0])
        self.assertEqual(features["holiday"].tolist(), [0, 1])
        self.assertTrue(features["rainfall"].isna().all())

    def test_unknown_or_missing_flags_cannot_become_negative_observations(self):
        for field in ("school_day", "holiday"):
            for token in ("closed", "", "0"):
                with self.subTest(field=field, token=token):
                    bad = (token, "N") if field == "school_day" else ("Y", token)
                    self.write_csv([("Y", "N"), bad])
                    with self.assertRaises(ValueError) as caught:
                        build_kaggle_daily(self.source)
                    message = str(caught.exception)
                    received = repr(token) if token else "missing"
                    for detail in (field, "Y or N", "2025-01-02", f"got {received}"):
                        self.assertIn(detail, message)

    def test_renamed_calendar_column_identifies_missing_input(self):
        self.write_csv([("Y", "N")], holiday_header="public_holiday")
        with self.assertRaisesRegex(ValueError, "required.*holiday"):
            build_kaggle_daily(self.source)


if __name__ == "__main__":
    unittest.main()
