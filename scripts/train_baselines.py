#!/usr/bin/env python3
"""Train and compare multiple baseline models for VIC energy forecasting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline VIC energy models.")
    parser.add_argument(
        "--aemo-features",
        default="data/processed/features/aemo_daily_features.parquet",
        help="Path to AEMO daily feature table.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/model_metrics.json",
        help="Path to output metrics JSON.",
    )
    return parser.parse_args()


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: pd.Series, y_pred: np.ndarray) -> float:
    eps = 1e-9
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def time_split(df: pd.DataFrame, frac_train: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = max(1, int(len(df) * frac_train))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
    }


def safe_auc(y_true: pd.Series, y_score: np.ndarray) -> float | None:
    return float(roc_auc_score(y_true, y_score)) if y_true.nunique() > 1 else None


def filter_full_days(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "intervals" in out.columns:
        out = out[out["intervals"] == 288]
    if "next_day_intervals" in out.columns:
        out = out[out["next_day_intervals"] == 288]
    return out


def model_rows_to_report(rows: list[dict[str, Any]], sort_key: str, ascending: bool) -> tuple[list[dict[str, Any]], str]:
    sorted_rows = sorted(rows, key=lambda x: x.get(sort_key, np.inf if ascending else -np.inf), reverse=not ascending)
    best_model = sorted_rows[0]["model"] if sorted_rows else ""
    return sorted_rows, best_model


def train_regression_task(
    df: pd.DataFrame,
    target_col: str,
    baseline_col: str,
    feature_cols: list[str],
    model_dict: dict[str, Any],
) -> dict[str, Any]:
    data = filter_full_days(df)
    required = [target_col, baseline_col] + feature_cols
    data = data.dropna(subset=required).sort_values("date")

    if len(data) < 40:
        return {"error": f"Not enough rows for {target_col} model comparison."}

    train, test = time_split(data, 0.8)
    if len(test) == 0:
        return {"error": f"No holdout rows for {target_col} model comparison."}

    y_train = train[target_col]
    y_test = test[target_col]

    rows: list[dict[str, Any]] = []

    baseline_pred = test[baseline_col].to_numpy()
    baseline = regression_metrics(y_test, baseline_pred)
    rows.append({"model": "baseline_lag1", **baseline})

    for name, estimator in model_dict.items():
        estimator.fit(train[feature_cols], y_train)
        pred = estimator.predict(test[feature_cols])
        rows.append({"model": name, **regression_metrics(y_test, pred)})

    comparison, best_model = model_rows_to_report(rows, sort_key="mae", ascending=True)
    baseline_mae = next((r["mae"] for r in comparison if r["model"] == "baseline_lag1"), None)
    best_mae = next((r["mae"] for r in comparison if r["model"] == best_model), None)
    improvement = None
    if baseline_mae is not None and baseline_mae != 0 and best_mae is not None:
        improvement = float((baseline_mae - best_mae) / baseline_mae * 100.0)

    return {
        "rows_used": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "evaluation_metric": "mae",
        "baseline_model": "baseline_lag1",
        "baseline_mae": baseline_mae,
        "best_mae": best_mae,
        "best_model": best_model,
        "best_vs_baseline_mae_improvement_pct": improvement,
        "model_comparison": comparison,
    }


def classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    out["roc_auc"] = safe_auc(y_true, y_score) if y_score is not None else None
    return out


def train_spike_task(df: pd.DataFrame) -> dict[str, Any]:
    data = filter_full_days(df)
    required = [
        "next_day_price_spike",
        "max_rrp",
        "weighted_rrp_lag_1",
        "weighted_rrp_lag_7",
        "neg_price_share",
        "demand_mwh_lag_1",
        "day_of_week",
        "month",
    ]
    data = data.dropna(subset=required).sort_values("date").copy()
    data["target"] = data["next_day_price_spike"].astype(int)

    if len(data) < 60:
        return {"error": "Not enough rows for spike model comparison."}
    if data["target"].nunique() < 2:
        return {"error": "Spike target has only one class."}

    train, test = time_split(data, 0.8)
    if len(test) == 0:
        return {"error": "No holdout rows for spike model."}
    if train["target"].nunique() < 2:
        return {"error": "Training split has only one class for spike target."}

    features = [
        "max_rrp",
        "weighted_rrp_lag_1",
        "weighted_rrp_lag_7",
        "neg_price_share",
        "demand_mwh_lag_1",
        "day_of_week",
        "month",
    ]
    y_test = test["target"]

    rows: list[dict[str, Any]] = []

    baseline_pred = (test["max_rrp"].shift(1).fillna(test["max_rrp"]) >= 300).astype(int).to_numpy()
    rows.append({"model": "baseline_prev_spike_rule", **classification_metrics(y_test, baseline_pred, None)})

    models: dict[str, Any] = {
        "logistic_balanced": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    for name, model in models.items():
        model.fit(train[features], train["target"])
        pred = model.predict(test[features])
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(test[features])[:, 1]
        else:
            score = None
        rows.append({"model": name, **classification_metrics(y_test, pred, score)})

    comparison, best_model = model_rows_to_report(rows, sort_key="f1", ascending=False)

    baseline_f1 = next((r["f1"] for r in comparison if r["model"] == "baseline_prev_spike_rule"), None)
    best_f1 = next((r["f1"] for r in comparison if r["model"] == best_model), None)
    improvement = None
    if baseline_f1 is not None and best_f1 is not None:
        improvement = float((best_f1 - baseline_f1) * 100.0)

    return {
        "rows_used": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "positive_rate": float(data["target"].mean()),
        "test_positive_count": int((y_test == 1).sum()),
        "test_negative_count": int((y_test == 0).sum()),
        "evaluation_metric": "f1",
        "baseline_model": "baseline_prev_spike_rule",
        "baseline_f1": baseline_f1,
        "best_f1": best_f1,
        "best_model": best_model,
        "best_vs_baseline_f1_delta_points": improvement,
        "model_comparison": comparison,
    }


def build_findings(report: dict[str, Any]) -> list[str]:
    findings: list[str] = []

    demand = report["tasks"]["demand_next_day"]
    if "error" not in demand:
        demand_gain = demand.get("best_vs_baseline_mae_improvement_pct")
        demand_gain_txt = f"{demand_gain:.2f}%" if demand_gain is not None else "N/A"
        findings.append(
            f"Demand forecast: {demand['best_model']} reached MAE {demand['best_mae']:.2f}, improving {demand_gain_txt} vs lag baseline."
        )

    price = report["tasks"]["price_next_day"]
    if "error" not in price:
        price_gain = price.get("best_vs_baseline_mae_improvement_pct")
        price_gain_txt = f"{price_gain:.2f}%" if price_gain is not None else "N/A"
        findings.append(
            f"Price forecast: {price['best_model']} reached MAE {price['best_mae']:.2f}, improving {price_gain_txt} vs lag baseline."
        )

    spike = report["tasks"]["spike_next_day"]
    if "error" not in spike:
        best = spike["model_comparison"][0]
        findings.append(
            f"Spike alerting: {spike['best_model']} reached F1 {best['f1']:.3f}, recall {best['recall']:.3f}, precision {best['precision']:.3f}."
        )
        findings.append(
            f"Spike class is imbalanced ({spike['positive_rate'] * 100:.1f}% positive days), so recall/F1 matter more than raw accuracy."
        )

    findings.append(
        "Kaggle (2015-2020) and AEMO (2025-2026) are profiled together but trained separately due to a real date gap in available sources."
    )
    return findings


def main() -> None:
    args = parse_args()
    frame = pd.read_parquet(args.aemo_features).sort_values("date")

    demand_models = {
        "linear_regression": LinearRegression(),
        "ridge_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))]
        ),
        "elastic_net": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("model", ElasticNet(alpha=0.1, l1_ratio=0.3, random_state=42, max_iter=10000)),
            ]
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    price_models = {
        "linear_regression": LinearRegression(),
        "ridge_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))]
        ),
        "elastic_net": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("model", ElasticNet(alpha=0.1, l1_ratio=0.3, random_state=42, max_iter=10000)),
            ]
        ),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    demand_features = [
        "demand_mwh_lag_1",
        "demand_mwh_lag_7",
        "demand_mwh_roll_mean_7",
        "weighted_rrp",
        "neg_price_share",
        "day_of_week",
        "month",
    ]
    price_features = [
        "weighted_rrp_lag_1",
        "weighted_rrp_lag_7",
        "weighted_rrp_roll_mean_7",
        "demand_mwh",
        "neg_price_share",
        "day_of_week",
        "month",
    ]

    report: dict[str, Any] = {
        "dataset": {
            "path": args.aemo_features,
            "rows": int(len(frame)),
            "min_date": str(pd.to_datetime(frame["date"]).min().date()),
            "max_date": str(pd.to_datetime(frame["date"]).max().date()),
        },
        "tasks": {
            "demand_next_day": train_regression_task(
                frame,
                target_col="next_day_demand_mwh",
                baseline_col="demand_mwh_lag_1",
                feature_cols=demand_features,
                model_dict=demand_models,
            ),
            "price_next_day": train_regression_task(
                frame,
                target_col="next_day_weighted_rrp",
                baseline_col="weighted_rrp_lag_1",
                feature_cols=price_features,
                model_dict=price_models,
            ),
            "spike_next_day": train_spike_task(frame),
        },
    }
    report["high_level_findings"] = build_findings(report)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"saved: {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
