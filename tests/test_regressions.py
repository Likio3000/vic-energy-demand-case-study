import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


build_features = load_module("build_features_module", "scripts/build_features.py")
predict_latest_vic = load_module("predict_latest_vic_module", "scripts/predict_latest_vic.py")
train_baselines = load_module("train_baselines_module", "scripts/train_baselines.py")
train_kaggle_benchmarks = load_module(
    "train_kaggle_benchmarks_module",
    "scripts/train_kaggle_benchmarks.py",
)


class RegressionFixTests(unittest.TestCase):
    def test_demo_fixture_matches_kaggle_targets(self) -> None:
        frame = pd.read_csv(ROOT / "examples/synthetic_daily_demand.csv", parse_dates=["date"])
        targets = train_kaggle_benchmarks.next_day_series(frame, "demand_mwh")
        self.assertEqual(targets.dropna().to_dict(), {0: 120, 2: 105})

    def test_next_day_binary_label_preserves_gaps_and_missing(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"]),
                "max_rrp": [10.0, 450.0, 20.0],
            }
        )

        labels = build_features.next_day_binary_label(frame, "max_rrp", 300.0, "date")

        self.assertEqual(int(labels.iloc[0]), 1)
        self.assertTrue(pd.isna(labels.iloc[1]))
        self.assertTrue(pd.isna(labels.iloc[2]))

    def test_predict_latest_filters_out_partial_days(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-02-18", "2026-02-19", "2026-02-20"]),
                "intervals": [288, 1, 288],
            }
        )

        filtered = predict_latest_vic.filter_complete_days(frame)

        self.assertListEqual(filtered["intervals"].tolist(), [288, 288])
        self.assertListEqual(
            filtered["date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-02-18", "2026-02-20"],
        )

    def test_kaggle_high_price_baseline_uses_current_day_flag(self) -> None:
        rows = 150
        target = np.tile([0, 1], rows // 2)
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=rows, freq="D"),
                "next_day_high_price": target,
                "current_day_high_price": target,
                "RRP_lag_1": np.where(target == 1, 130.0, 40.0),
                "RRP_lag_7": np.where(target == 1, 125.0, 35.0),
                "RRP_roll_mean_7": np.where(target == 1, 120.0, 30.0),
                "demand_lag_1": np.linspace(90000, 110000, rows),
                "frac_at_neg_RRP": np.where(target == 1, 0.0, 0.2),
                "min_temperature": np.linspace(8.0, 18.0, rows),
                "max_temperature": np.linspace(18.0, 34.0, rows),
                "solar_exposure": np.linspace(10.0, 24.0, rows),
                "rainfall": np.where(target == 1, 0.0, 2.0),
                "day_of_week": np.arange(rows) % 7,
                "month": ((np.arange(rows) // 30) % 12) + 1,
                "is_weekend": (np.arange(rows) % 7 >= 5).astype(int),
                "school_day": (np.arange(rows) % 7 < 5).astype(int),
                "holiday": np.zeros(rows, dtype=int),
            }
        )

        result = train_kaggle_benchmarks.train_high_price_task(frame)

        self.assertEqual(result["baseline_model"], "baseline_current_high_price_day")
        self.assertAlmostEqual(result["baseline_f1"], 1.0)

    def test_spike_baseline_uses_current_day_spike_rule(self) -> None:
        rows = 120
        target = np.tile([0, 1], rows // 2)
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-01", periods=rows, freq="D"),
                "next_day_price_spike": target,
                "max_rrp": np.where(target == 1, 350.0, 50.0),
                "weighted_rrp_lag_1": np.where(target == 1, 120.0, 40.0),
                "weighted_rrp_lag_7": np.where(target == 1, 115.0, 35.0),
                "neg_price_share": np.where(target == 1, 0.0, 0.1),
                "demand_mwh_lag_1": np.linspace(90000, 110000, rows),
                "day_of_week": np.arange(rows) % 7,
                "month": ((np.arange(rows) // 30) % 12) + 1,
                "intervals": np.full(rows, 288),
                "next_day_intervals": np.full(rows, 288),
            }
        )

        result = train_baselines.train_spike_task(frame)

        self.assertEqual(result["baseline_model"], "baseline_current_spike_rule")
        self.assertAlmostEqual(result["baseline_f1"], 1.0)

    def test_kaggle_regression_selects_without_test_labels(self) -> None:
        def evaluate(test_target: float) -> dict:
            frame = pd.DataFrame({
                "date": pd.date_range("2025-01-01", periods=120),
                "target": [100] * 72 + [120] * 24 + [test_target] * 24,
                "lag": 100,
            })
            return train_kaggle_benchmarks.train_regression_task(
                frame.iloc[::-1],  # Split by date even when the newest rows arrive first.
                target_col="target",
                baseline_col="lag",
                feature_cols=["lag"],
                model_dict={
                    "constant": DummyRegressor(strategy="constant", constant=160),
                    "mean": DummyRegressor(strategy="mean"),
                },
            )

        # The constant predicts the first holdout perfectly, but loses on validation.
        first = evaluate(160)
        second = evaluate(105)
        scores = first["validation_model_comparison"]
        self.assertEqual(
            [(row["model"], row["mae"]) for row in scores],
            [("mean", 20), ("constant", 40)],
        )
        self.assertEqual(second["validation_model_comparison"], scores)
        self.assertEqual(first["best_model"], "mean")
        self.assertEqual(second["best_model"], "mean")

        # Refitting on train + validation raises the mean from 100 to 105.
        self.assertEqual(first["selected_model_test_metrics"]["mae"], 55)
        self.assertEqual(second["selected_model_test_metrics"]["mae"], 0)

    def test_regression_tasks_report_validation_selection(self) -> None:
        rows = 120
        dates = pd.date_range("2023-01-01", periods=rows, freq="D")
        x = np.linspace(0.0, 10.0, rows)
        frame = pd.DataFrame(
            {
                "date": dates,
                "target": 2.0 * x + 1.0,
                "baseline": 2.0 * x + 2.5,
                "feature_a": x,
            }
        )

        result = train_baselines.train_regression_task(
            frame,
            target_col="target",
            baseline_col="baseline",
            feature_cols=["feature_a"],
            model_dict={"linear_regression": LinearRegression()},
        )

        self.assertEqual(result["model_selection_metric"], "validation_mae")
        self.assertEqual(result["evaluation_metric"], "test_mae")
        self.assertIn("validation_model_comparison", result)
        self.assertIn("selected_model_test_metrics", result)
        self.assertGreater(result["validation_rows"], 0)


if __name__ == "__main__":
    unittest.main()
