#!/usr/bin/env python3
"""Train and compare benchmark models on the Kaggle VIC daily dataset."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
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

if __package__:
    from .build_features import check_unique_kaggle_days
else:
    from build_features import check_unique_kaggle_days


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train benchmark models on Kaggle VIC daily features.")
    parser.add_argument(
        "--kaggle-features",
        default="data/processed/features/kaggle_daily_features.parquet",
        help="Path to Kaggle daily feature table.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/kaggle_model_metrics.json",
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


def classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    out["roc_auc"] = safe_auc(y_true, y_score) if y_score is not None else None
    return out


def model_rows_to_report(rows: list[dict[str, Any]], sort_key: str, ascending: bool) -> tuple[list[dict[str, Any]], str]:
    sorted_rows = sorted(rows, key=lambda x: x.get(sort_key, np.inf if ascending else -np.inf), reverse=not ascending)
    best_model = sorted_rows[0]["model"] if sorted_rows else ""
    return sorted_rows, best_model


def drop_lag_warmup_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    lag_cols = [
        "demand_lag_1",
        "demand_lag_7",
        "demand_roll_mean_7",
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
    ]
    before = len(df)
    out = df.dropna(subset=lag_cols).copy()
    dropped = before - len(out)
    return out, dropped


def next_day_series(df: pd.DataFrame, value_col: str, date_col: str = "date") -> pd.Series:
    current_dates = pd.to_datetime(df[date_col])
    next_dates = current_dates.shift(-1)
    next_values = df[value_col].shift(-1)
    consecutive_mask = next_dates.eq(current_dates + pd.Timedelta(days=1))
    return next_values.where(consecutive_mask)


def next_day_binary_label(
    df: pd.DataFrame,
    value_col: str,
    threshold: float,
    date_col: str = "date",
) -> pd.Series:
    next_values = next_day_series(df, value_col=value_col, date_col=date_col)
    out = pd.Series(pd.NA, index=df.index, dtype="Int64")
    mask = next_values.notna()
    out.loc[mask] = (next_values.loc[mask] >= threshold).astype("Int64")
    return out


def train_regression_task(
    df: pd.DataFrame,
    target_col: str,
    baseline_col: str,
    feature_cols: list[str],
    model_dict: dict[str, Any],
) -> dict[str, Any]:
    required = [target_col, baseline_col] + feature_cols
    data = df.dropna(subset=required).sort_values("date")

    if len(data) < 120:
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
        "split": {
            "train_start": str(train["date"].min().date()),
            "train_end": str(train["date"].max().date()),
            "validation_start": str(val["date"].min().date()),
            "validation_end": str(val["date"].max().date()),
            "test_start": str(test["date"].min().date()),
            "test_end": str(test["date"].max().date()),
        },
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


def train_high_price_task(df: pd.DataFrame) -> dict[str, Any]:
    required = [
        "next_day_high_price",
        "current_day_high_price",
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
        "demand_lag_1",
        "frac_at_neg_RRP",
        "min_temperature",
        "max_temperature",
        "solar_exposure",
        "rainfall",
        "day_of_week",
        "month",
        "is_weekend",
        "school_day",
        "holiday",
    ]
    data = df.dropna(subset=required).sort_values("date").copy()
    data["target"] = data["next_day_high_price"].astype(int)

    if len(data) < 120:
        return {"error": "Not enough rows for next-day high-price comparison."}
    if data["target"].nunique() < 2:
        return {"error": "High-price target has only one class."}

    train, val, test = time_train_val_test_split(data, train_frac=0.6, val_frac=0.2)
    if len(val) == 0 or len(test) == 0:
        return {"error": "Need non-empty validation and test rows for next-day high-price task."}
    if train["target"].nunique() < 2:
        return {"error": "Training split has only one class for next-day high-price task."}
    if val["target"].nunique() < 2:
        return {"error": "Validation split has only one class for next-day high-price task."}

    features = [
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
        "demand_lag_1",
        "frac_at_neg_RRP",
        "min_temperature",
        "max_temperature",
        "solar_exposure",
        "rainfall",
        "day_of_week",
        "month",
        "is_weekend",
        "school_day",
        "holiday",
    ]
    baseline_pred = test["current_day_high_price"].astype(int).to_numpy()
    baseline_metrics = classification_metrics(test["target"], baseline_pred, None)

    models: dict[str, Any] = {
        "logistic_balanced": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear")),
            ]
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    validation_rows: list[dict[str, Any]] = []
    for name, model in models.items():
        candidate = clone(model)
        candidate.fit(train[features], train["target"])
        pred = candidate.predict(val[features])
        score = candidate.predict_proba(val[features])[:, 1] if hasattr(candidate, "predict_proba") else None
        validation_rows.append({"model": name, **classification_metrics(val["target"], pred, score)})

    validation_comparison, best_model = model_rows_to_report(
        validation_rows,
        sort_key="f1",
        ascending=False,
    )
    if not best_model:
        return {"error": "Could not select a best model for next-day high-price task."}

    selected_model = clone(models[best_model])
    train_val = pd.concat([train, val], ignore_index=False)
    selected_model.fit(train_val[features], train_val["target"])
    selected_pred = selected_model.predict(test[features])
    selected_score = (
        selected_model.predict_proba(test[features])[:, 1]
        if hasattr(selected_model, "predict_proba")
        else None
    )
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
        "split": {
            "train_start": str(train["date"].min().date()),
            "train_end": str(train["date"].max().date()),
            "validation_start": str(val["date"].min().date()),
            "validation_end": str(val["date"].max().date()),
            "test_start": str(test["date"].min().date()),
            "test_end": str(test["date"].max().date()),
        },
        "model_selection_metric": "validation_f1",
        "evaluation_metric": "test_f1",
        "baseline_model": "baseline_current_high_price_day",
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
        gain = demand.get("best_vs_baseline_mae_improvement_pct")
        gain_txt = f"{gain:.2f}%" if gain is not None else "N/A"
        findings.append(
            f"Demand forecast: validation selected {demand['best_model']}, which reached test MAE {demand['best_mae']:.2f}, improving {gain_txt} vs lag baseline."
        )

    price = report["tasks"]["rrp_next_day"]
    if "error" not in price:
        gain = price.get("best_vs_baseline_mae_improvement_pct")
        gain_txt = f"{gain:.2f}%" if gain is not None else "N/A"
        findings.append(
            f"Price forecast: validation selected {price['best_model']}, which reached test MAE {price['best_mae']:.2f}, improving {gain_txt} vs lag baseline."
        )

    spike = report["tasks"]["high_price_next_day"]
    if spike.get("test_positive_count") == 0:
        findings.append(
            f"None of the {spike['test_negative_count']} test days had high prices. "
            "Recall is undefined and recorded as zero by convention."
        )
    elif spike.get("test_negative_count") == 0:
        findings.append(
            f"All {spike['test_positive_count']} test days had high prices. "
            "The false-positive rate cannot be measured."
        )
    elif "error" not in spike:
        best = spike["selected_model_test_metrics"]
        findings.append(
            f"High-price alerting: validation selected {spike['best_model']}, which reached test F1 {best['f1']:.3f}, recall {best['recall']:.3f}, precision {best['precision']:.3f}."
        )
        findings.append(
            f"High-price class is imbalanced ({spike['positive_rate'] * 100:.1f}% positive days), so recall/F1 are primary metrics."
        )

    findings.append(
        "This benchmark follows common high-vote Kaggle patterns: lag/rolling features, weather/calendar covariates, and a strict time-ordered train/validation/test split."
    )
    findings.append(
        "Leakage guard: no same-day demand target leakage in features for next-day tasks."
    )
    return findings


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    args = parse_args()
    frame = pd.read_parquet(args.kaggle_features).sort_values("date").copy()
    frame["date"] = pd.to_datetime(frame["date"])
    check_unique_kaggle_days(frame["date"])

    frame["next_day_demand"] = next_day_series(frame, "demand", "date")
    frame["next_day_RRP"] = next_day_series(frame, "RRP", "date")
    frame["next_day_high_price"] = next_day_binary_label(frame, "RRP", 100.0, "date")
    frame["current_day_high_price"] = (frame["RRP"] >= 100).astype("Int64")
    frame, dropped_for_lag_rows = drop_lag_warmup_rows(frame)

    demand_models = {
        "linear_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "ridge_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", Ridge(alpha=0.5, random_state=42))]
        ),
        "elastic_net": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("model", ElasticNet(alpha=0.03, l1_ratio=0.2, random_state=42, max_iter=20000)),
            ]
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=3,
            subsample=0.8,
            random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=900,
            max_depth=16,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    }
    price_models = {
        "linear_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "ridge_regression": Pipeline(
            steps=[("scale", StandardScaler()), ("model", Ridge(alpha=0.3, random_state=42))]
        ),
        "elastic_net": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("model", ElasticNet(alpha=0.02, l1_ratio=0.15, random_state=42, max_iter=20000)),
            ]
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=900,
            learning_rate=0.02,
            max_depth=2,
            min_samples_leaf=4,
            subsample=0.85,
            random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=1000,
            max_depth=14,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    }

    demand_features = [
        "demand_lag_1",
        "demand_lag_7",
        "demand_roll_mean_7",
        "RRP_lag_1",
        "frac_at_neg_RRP",
        "min_temperature",
        "max_temperature",
        "solar_exposure",
        "rainfall",
        "day_of_week",
        "month",
        "is_weekend",
        "school_day",
        "holiday",
    ]
    price_features = [
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
        "demand_lag_1",
        "demand_lag_7",
        "frac_at_neg_RRP",
        "min_temperature",
        "max_temperature",
        "solar_exposure",
        "rainfall",
        "day_of_week",
        "month",
        "is_weekend",
        "school_day",
        "holiday",
    ]

    report: dict[str, Any] = {
        "dataset": {
            "path": args.kaggle_features,
            "rows": int(len(frame)),
            "dropped_for_lag_rows": int(dropped_for_lag_rows),
            "min_date": str(frame["date"].min().date()),
            "max_date": str(frame["date"].max().date()),
        },
        "validation_setup": {
            "approach": "time_ordered_train_validation_test",
            "fractions": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "selection_rule": "select the best model on validation, then refit on train+validation before one-time test evaluation",
            "model_suite": [
                "linear_regression",
                "ridge_regression",
                "elastic_net",
                "gradient_boosting",
                "random_forest",
            ],
            "leakage_guards": [
                "No future dates in training features",
                "No same-day target leakage for next-day tasks",
            ],
        },
        "tasks": {
            "demand_next_day": train_regression_task(
                frame,
                target_col="next_day_demand",
                baseline_col="demand_lag_1",
                feature_cols=demand_features,
                model_dict=demand_models,
            ),
            "rrp_next_day": train_regression_task(
                frame,
                target_col="next_day_RRP",
                baseline_col="RRP_lag_1",
                feature_cols=price_features,
                model_dict=price_models,
            ),
            "high_price_next_day": train_high_price_task(frame),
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
