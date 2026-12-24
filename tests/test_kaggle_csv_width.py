"""A missing field must not shift a demand reading into the price column."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.build_features import build_kaggle_daily


HEADER = (
    "date,demand,RRP,demand_pos_RRP,RRP_positive,demand_neg_RRP,RRP_negative,"
    "frac_at_neg_RRP,min_temperature,max_temperature,solar_exposure,rainfall,school_day,holiday"
)
ROW = "2025-01-01,700,50,700,50,0,0,0,10,20,12,0,Y,N"


class KaggleCsvWidthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "daily.csv"

    def test_missing_price_field_would_move_700_mwh_into_rrp(self):
        short = "2025-01-02,700,700,50,0,0,0,10,20,12,0,Y,N"
        self.source.write_text(f"{HEADER}\n{ROW}\n{short}\n")
        with self.assertRaisesRegex(ValueError, "line 3.*expected 14 fields.*got 13"):
            build_kaggle_daily(self.source)

    def test_extra_field_cannot_become_an_implicit_index(self):
        self.source.write_text(f"{HEADER}\n1,{ROW}\n")
        with self.assertRaisesRegex(ValueError, "line 2.*expected 14 fields.*got 15"):
            build_kaggle_daily(self.source)

    def test_empty_price_and_quoted_notes_preserve_alignment(self):
        missing = "2025-01-02,700,,700,50,0,0,0,10,20,12,0,Y,N"
        self.source.write_text(
            f'{HEADER},notes\n{ROW},"comma, and\nnewline"\n\n{missing},ok\n',
            encoding="utf-8-sig",
        )
        frame = build_kaggle_daily(self.source)
        self.assertEqual(len(frame), 2)
        self.assertTrue(pd.isna(frame.iloc[1]["RRP"]))
        self.assertEqual(frame.iloc[1]["demand_pos_RRP"], 700)
        self.assertEqual(frame.iloc[1]["RRP_lag_1"], 50)
