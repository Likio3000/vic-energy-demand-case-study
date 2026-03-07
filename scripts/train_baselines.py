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
from sklearn.base import clone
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


def time_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_end = max(1, int(len(df) * train_frac))
    val_end = max(train_end + 1, int(len(df) * (train_frac + val_frac)))
    val_end = min(val_end, len(df) - 1)
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )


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

    train, val, test = time_train_val_test_split(data, train_frac=0.6, val_frac=0.2)
    if len(val) == 0 or len(test) == 0:
        return {"error": f"Need non-empty validation and test rows for {target_col} comparison."}

    validation_rows: list[dict[str, Any]] = []
    for name, estimator in model_dict.items():
        candidate = clone(estimator)
        candidate.fit(train[feature_cols], train[target_col])
        pred = candidate.predict(val[feature_cols])
        validation_rows.append({"model": name, **regression_metrics(val[target_col], pred)})

    validation_comparison, best_model = model_rows_to_report(
        validation_rows,
        sort_key="mae",
        ascending=True,
    )
    if not best_model:
        return {"error": f"Could not select a best model for {target_col}."}

    selected_model = clone(model_dict[best_model])
    train_val = pd.concat([train, val], ignore_index=False)
    selected_model.fit(train_val[feature_cols], train_val[target_col])
    test_pred = selected_model.predict(test[feature_cols])

    baseline = regression_metrics(test[target_col], test[baseline_col].to_numpy())
    selected_test_metrics = regression_metrics(test[target_col], test_pred)
    baseline_mae = baseline["mae"]
    best_mae = selected_test_metrics["mae"]
    improvement = None
    if baseline_mae is not None and baseline_mae != 0 and best_mae is not None:
        improvement = float((baseline_mae - best_mae) / baseline_mae * 100.0)

    return {
        "rows_used": int(len(data)),
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "model_selection_metric": "validation_mae",
        "evaluation_metric": "test_mae",
        "baseline_model": "baseline_lag1",
        "baseline_mae": baseline_mae,
        "best_mae": best_mae,
        "best_model": best_model,
        "best_vs_baseline_mae_improvement_pct": improvement,
        "baseline_test_metrics": baseline,
        "selected_model_test_metrics": selected_test_metrics,
        "validation_model_comparison": validation_comparison,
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

    train, val, test = time_train_val_test_split(data, train_frac=0.6, val_frac=0.2)
    if len(val) == 0 or len(test) == 0:
        return {"error": "Need non-empty validation and test rows for spike model."}
    if train["target"].nunique() < 2:
        return {"error": "Training split has only one class for spike target."}
    if val["target"].nunique() < 2:
        return {"error": "Validation split has only one class for spike target."}

    features = [
        "max_rrp",
        "weighted_rrp_lag_1",
        "weighted_rrp_lag_7",
        "neg_price_share",
        "demand_mwh_lag_1",
        "day_of_week",
        "month",
    ]
    baseline_pred = (test["max_rrp"] >= 300).astype(int).to_numpy()
    baseline_metrics = classification_metrics(test["target"], baseline_pred, None)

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

    validation_rows: list[dict[str, Any]] = []
    for name, model in models.items():
        candidate = clone(model)
        candidate.fit(train[features], train["target"])
        pred = candidate.predict(val[features])
        if hasattr(candidate, "predict_proba"):
            score = candidate.predict_proba(val[features])[:, 1]
        else:
            score = None
        validation_rows.append({"model": name, **classification_metrics(val["target"], pred, score)})

    validation_comparison, best_model = model_rows_to_report(
        validation_rows,
        sort_key="f1",
        ascending=False,
    )
    if not best_model:
        return {"error": "Could not select a best model for spike task."}

    selected_model = clone(models[best_model])
    train_val = pd.concat([train, val], ignore_index=False)
    selected_model.fit(train_val[features], train_val["target"])
    selected_pred = selected_model.predict(test[features])
    if hasattr(selected_model, "predict_proba"):
        selected_score = selected_model.predict_proba(test[features])[:, 1]
    else:
        selected_score = None
    selected_test_metrics = classification_metrics(test["target"], selected_pred, selected_score)

    baseline_f1 = baseline_metrics["f1"]
    best_f1 = selected_test_metrics["f1"]
    improvement = None
    if baseline_f1 is not None and best_f1 is not None:
        improvement = float((best_f1 - baseline_f1) * 100.0)

    return {
        "rows_used": int(len(data)),
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "positive_rate": float(data["target"].mean()),
        "test_positive_count": int((test["target"] == 1).sum()),
        "test_negative_count": int((test["target"] == 0).sum()),
        "model_selection_metric": "validation_f1",
        "evaluation_metric": "test_f1",
        "baseline_model": "baseline_current_spike_rule",
        "baseline_f1": baseline_f1,
        "best_f1": best_f1,
        "best_model": best_model,
        "best_vs_baseline_f1_delta_points": improvement,
        "baseline_test_metrics": baseline_metrics,
        "selected_model_test_metrics": selected_test_metrics,
        "validation_model_comparison": validation_comparison,
    }


def build_findings(report: dict[str, Any]) -> list[str]:
    findings: list[str] = []

    demand = report["tasks"]["demand_next_day"]
    if "error" not in demand:
        demand_gain = demand.get("best_vs_baseline_mae_improvement_pct")
        demand_gain_txt = f"{demand_gain:.2f}%" if demand_gain is not None else "N/A"
        findings.append(
            f"Demand forecast: validation selected {demand['best_model']}, which reached test MAE {demand['best_mae']:.2f}, improving {demand_gain_txt} vs lag baseline."
        )

    price = report["tasks"]["price_next_day"]
    if "error" not in price:
        price_gain = price.get("best_vs_baseline_mae_improvement_pct")
        price_gain_txt = f"{price_gain:.2f}%" if price_gain is not None else "N/A"
        findings.append(
            f"Price forecast: validation selected {price['best_model']}, which reached test MAE {price['best_mae']:.2f}, improving {price_gain_txt} vs lag baseline."
        )

    spike = report["tasks"]["spike_next_day"]
    if "error" not in spike:
        best = spike["selected_model_test_metrics"]
        findings.append(
            f"Spike alerting: validation selected {spike['best_model']}, which reached test F1 {best['f1']:.3f}, recall {best['recall']:.3f}, precision {best['precision']:.3f}."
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
        "validation_setup": {
            "approach": "time_ordered_train_validation_test",
            "fractions": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "selection_rule": "select the best model on validation, then refit on train+validation before one-time test evaluation",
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
