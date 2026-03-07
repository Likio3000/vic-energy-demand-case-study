#!/usr/bin/env python3
"""Compare model performance with less data (Kaggle-only) vs more data (Kaggle + AEMO)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train data-volume study: Kaggle-only vs Kaggle+AEMO on a shared recent holdout."
    )
    parser.add_argument(
        "--kaggle-features",
        default="data/processed/features/kaggle_daily_features.parquet",
        help="Path to Kaggle daily feature table.",
    )
    parser.add_argument(
        "--aemo-compatible-features",
        default="data/processed/features/aemo_kaggle_compatible_full_20201007_20260219.parquet",
        help="Path to Kaggle-compatible AEMO daily feature table.",
    )
    parser.add_argument(
        "--test-days",
        type=int,
        default=365,
        help="Number of most-recent days used for shared holdout evaluation.",
    )
    parser.add_argument(
        "--recent-train-days",
        type=int,
        default=730,
        help="Window size (days) for recent-only training track prior to holdout start.",
    )
    parser.add_argument(
        "--high-price-threshold",
        type=float,
        default=100.0,
        help="AUD/MWh threshold for high-price day target.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/data_volume_study_metrics.json",
        help="Output metrics JSON.",
    )
    return parser.parse_args()


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: pd.Series, y_pred: np.ndarray) -> float:
    eps = 1e-9
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
    }


def safe_auc(y_true: pd.Series, y_score: np.ndarray) -> float | None:
    return float(roc_auc_score(y_true, y_score)) if y_true.nunique() > 1 else None


def classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    out["roc_auc"] = safe_auc(y_true, y_score) if y_score is not None else None
    return out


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
    return out, before - len(out)


def filter_complete_days(df: pd.DataFrame, intervals_col: str = "intervals") -> pd.DataFrame:
    out = df.copy()
    if intervals_col in out.columns:
        out = out[out[intervals_col] == 288].copy()
    return out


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


def pick_recent_test_start(df: pd.DataFrame, test_days: int) -> pd.Timestamp:
    if len(df) <= test_days:
        raise ValueError("Not enough rows to create requested holdout window.")
    unique_dates = sorted(pd.to_datetime(df["date"]).dt.normalize().unique())
    if len(unique_dates) <= test_days:
        raise ValueError("Not enough unique dates for requested holdout window.")
    return pd.Timestamp(unique_dates[-test_days])


def train_eval_regression_track(
    data: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    feature_cols: list[str],
    target_col: str,
    baseline_col: str,
    model: Any,
) -> dict[str, Any]:
    required = feature_cols + [target_col, baseline_col]
    frame = data.dropna(subset=required).sort_values("date").copy()
    train = frame[train_mask.loc[frame.index]]
    test = frame[test_mask.loc[frame.index]]

    if train.empty or test.empty:
        return {"error": "Empty train/test split after required-column filtering."}

    model.fit(train[feature_cols], train[target_col])
    pred = model.predict(test[feature_cols])
    model_m = regression_metrics(test[target_col], pred)
    base_m = regression_metrics(test[target_col], test[baseline_col].to_numpy())

    gain = None
    if base_m["mae"] != 0:
        gain = float((base_m["mae"] - model_m["mae"]) / base_m["mae"] * 100.0)

    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "baseline_mae": base_m["mae"],
        "model_mae": model_m["mae"],
        "model_rmse": model_m["rmse"],
        "model_mape_pct": model_m["mape_pct"],
        "model_vs_baseline_mae_improvement_pct": gain,
    }


def train_eval_class_track(
    data: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    feature_cols: list[str],
    target_col: str,
    baseline_col: str,
    model: Any,
) -> dict[str, Any]:
    required = feature_cols + [target_col, baseline_col]
    frame = data.dropna(subset=required).sort_values("date").copy()
    frame[target_col] = frame[target_col].astype(int)

    train = frame[train_mask.loc[frame.index]]
    test = frame[test_mask.loc[frame.index]]

    if train.empty or test.empty:
        return {"error": "Empty train/test split after required-column filtering."}
    if train[target_col].nunique() < 2:
        return {"error": "Training split has only one class."}
    if test[target_col].nunique() < 2:
        return {"error": "Test split has only one class."}

    model.fit(train[feature_cols], train[target_col])
    pred = model.predict(test[feature_cols])
    score = model.predict_proba(test[feature_cols])[:, 1] if hasattr(model, "predict_proba") else None
    model_m = classification_metrics(test[target_col], pred, score)
    base_pred = test[baseline_col].astype(int).to_numpy()
    base_m = classification_metrics(test[target_col], base_pred, None)

    gain = float((model_m["f1"] - base_m["f1"]) * 100.0)

    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_positive_rate": float(test[target_col].mean()),
        "test_positive_count": int((test[target_col] == 1).sum()),
        "test_negative_count": int((test[target_col] == 0).sum()),
        "baseline_f1": base_m["f1"],
        "baseline_recall": base_m["recall"],
        "model_f1": model_m["f1"],
        "model_recall": model_m["recall"],
        "model_precision": model_m["precision"],
        "model_roc_auc": model_m["roc_auc"],
        "model_vs_baseline_f1_delta_points": gain,
    }


def pct_delta(old: float | None, new: float | None, smaller_is_better: bool) -> float | None:
    if old is None or new is None:
        return None
    if old == 0:
        return None
    if smaller_is_better:
        return float((old - new) / old * 100.0)
    return float((new - old) / abs(old) * 100.0)


def track_metric(
    tracks: dict[str, Any],
    track_name: str,
    task_name: str,
    metric_name: str,
) -> float | None:
    task = tracks.get(track_name, {}).get("tasks", {}).get(task_name, {})
    if not isinstance(task, dict) or "error" in task:
        return None
    val = task.get(metric_name)
    if val is None:
        return None
    return float(val)


def main() -> None:
    args = parse_args()

    kaggle = pd.read_parquet(args.kaggle_features).sort_values("date").copy()
    kaggle["date"] = pd.to_datetime(kaggle["date"])
    kaggle["source"] = "kaggle"

    aemo = pd.read_parquet(args.aemo_compatible_features).sort_values("date").copy()
    aemo["date"] = pd.to_datetime(aemo["date"])
    aemo = filter_complete_days(aemo)
    aemo["source"] = "aemo_harmonized"

    shared_cols = sorted(set(kaggle.columns).intersection(aemo.columns).difference({"source"}))
    cols = ["source", *shared_cols]
    full = pd.concat([kaggle[cols], aemo[cols]], ignore_index=True).sort_values("date")
    full = full.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    full, dropped_for_lag = drop_lag_warmup_rows(full)

    full["next_day_demand"] = next_day_series(full, "demand", "date")
    full["next_day_RRP"] = next_day_series(full, "RRP", "date")
    full["next_day_high_price"] = next_day_binary_label(
        full,
        value_col="RRP",
        threshold=args.high_price_threshold,
        date_col="date",
    )
    full["current_day_high_price"] = (full["RRP"] >= args.high_price_threshold).astype("Int64")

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
    spike_features = [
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

    test_start = pick_recent_test_start(full.dropna(subset=["next_day_demand", "next_day_RRP"]), args.test_days)
    train_mask_all = full["date"] < test_start
    train_mask_kaggle = train_mask_all & (full["source"] == "kaggle")
    recent_start = test_start - pd.Timedelta(days=int(args.recent_train_days))
    train_mask_recent = train_mask_all & (full["source"] == "aemo_harmonized") & (full["date"] >= recent_start)
    test_mask = full["date"] >= test_start

    tracks: dict[str, Any] = {}
    for track_name, train_mask in {
        "kaggle_only": train_mask_kaggle,
        "full_combined": train_mask_all,
        "recent_only": train_mask_recent,
    }.items():
        tracks[track_name] = {
            "train_start": str(full.loc[train_mask, "date"].min().date()) if train_mask.any() else None,
            "train_end": str(full.loc[train_mask, "date"].max().date()) if train_mask.any() else None,
            "train_rows_total": int(train_mask.sum()),
            "tasks": {
                "demand_next_day": train_eval_regression_track(
                    full,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    feature_cols=demand_features,
                    target_col="next_day_demand",
                    baseline_col="demand_lag_1",
                    model=GradientBoostingRegressor(
                        n_estimators=700,
                        learning_rate=0.03,
                        max_depth=3,
                        min_samples_leaf=3,
                        subsample=0.8,
                        random_state=42,
                    ),
                ),
                "rrp_next_day": train_eval_regression_track(
                    full,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    feature_cols=price_features,
                    target_col="next_day_RRP",
                    baseline_col="RRP_lag_1",
                    model=RandomForestRegressor(
                        n_estimators=1000,
                        max_depth=14,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
                "high_price_next_day": train_eval_class_track(
                    full,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    feature_cols=spike_features,
                    target_col="next_day_high_price",
                    baseline_col="current_day_high_price",
                    model=GradientBoostingClassifier(random_state=42),
                ),
            },
        }

    ordered_tracks = [name for name in ["kaggle_only", "full_combined", "recent_only"] if name in tracks]

    demand_by_track = {
        name: track_metric(tracks, name, "demand_next_day", "model_mae")
        for name in ordered_tracks
    }
    rrp_by_track = {
        name: track_metric(tracks, name, "rrp_next_day", "model_mae")
        for name in ordered_tracks
    }
    spike_by_track = {
        name: track_metric(tracks, name, "high_price_next_day", "model_f1")
        for name in ordered_tracks
    }

    comparison = {
        "demand_next_day": {
            "metric": "mae",
            "by_track": demand_by_track,
            "deltas_pct": {
                "full_vs_kaggle": pct_delta(
                    demand_by_track.get("kaggle_only"),
                    demand_by_track.get("full_combined"),
                    smaller_is_better=True,
                ),
                "recent_vs_kaggle": pct_delta(
                    demand_by_track.get("kaggle_only"),
                    demand_by_track.get("recent_only"),
                    smaller_is_better=True,
                ),
                "full_vs_recent": pct_delta(
                    demand_by_track.get("recent_only"),
                    demand_by_track.get("full_combined"),
                    smaller_is_better=True,
                ),
            },
            "full_vs_kaggle_improvement_pct": pct_delta(
                demand_by_track.get("kaggle_only"),
                demand_by_track.get("full_combined"),
                smaller_is_better=True,
            ),
        },
        "rrp_next_day": {
            "metric": "mae",
            "by_track": rrp_by_track,
            "deltas_pct": {
                "full_vs_kaggle": pct_delta(
                    rrp_by_track.get("kaggle_only"),
                    rrp_by_track.get("full_combined"),
                    smaller_is_better=True,
                ),
                "recent_vs_kaggle": pct_delta(
                    rrp_by_track.get("kaggle_only"),
                    rrp_by_track.get("recent_only"),
                    smaller_is_better=True,
                ),
                "full_vs_recent": pct_delta(
                    rrp_by_track.get("recent_only"),
                    rrp_by_track.get("full_combined"),
                    smaller_is_better=True,
                ),
            },
            "full_vs_kaggle_improvement_pct": pct_delta(
                rrp_by_track.get("kaggle_only"),
                rrp_by_track.get("full_combined"),
                smaller_is_better=True,
            ),
        },
        "high_price_next_day": {
            "metric": "f1",
            "by_track": spike_by_track,
            "deltas_pct": {
                "full_vs_kaggle": pct_delta(
                    spike_by_track.get("kaggle_only"),
                    spike_by_track.get("full_combined"),
                    smaller_is_better=False,
                ),
                "recent_vs_kaggle": pct_delta(
                    spike_by_track.get("kaggle_only"),
                    spike_by_track.get("recent_only"),
                    smaller_is_better=False,
                ),
                "full_vs_recent": pct_delta(
                    spike_by_track.get("recent_only"),
                    spike_by_track.get("full_combined"),
                    smaller_is_better=False,
                ),
            },
            "full_vs_kaggle_improvement_pct": pct_delta(
                spike_by_track.get("kaggle_only"),
                spike_by_track.get("full_combined"),
                smaller_is_better=False,
            ),
        },
    }

    findings: list[str] = []
    d_gain = comparison["demand_next_day"].get("full_vs_kaggle_improvement_pct")
    p_gain = comparison["rrp_next_day"].get("full_vs_kaggle_improvement_pct")
    s_gain = comparison["high_price_next_day"].get("full_vs_kaggle_improvement_pct")
    if d_gain is not None:
        findings.append(f"Demand MAE changed by {d_gain:.2f}% when moving from Kaggle-only to full-combined training.")
    if p_gain is not None:
        findings.append(f"Price MAE changed by {p_gain:.2f}% when moving from Kaggle-only to full-combined training.")
    if s_gain is not None:
        findings.append(f"High-price F1 changed by {s_gain:.2f}% when moving from Kaggle-only to full-combined training.")
    d_recent = comparison["demand_next_day"]["deltas_pct"].get("recent_vs_kaggle")
    p_recent = comparison["rrp_next_day"]["deltas_pct"].get("recent_vs_kaggle")
    s_recent = comparison["high_price_next_day"]["deltas_pct"].get("recent_vs_kaggle")
    if d_recent is not None:
        findings.append(f"Demand MAE changed by {d_recent:.2f}% when moving from Kaggle-only to recent-only training.")
    if p_recent is not None:
        findings.append(f"Price MAE changed by {p_recent:.2f}% when moving from Kaggle-only to recent-only training.")
    if s_recent is not None:
        findings.append(f"High-price F1 changed by {s_recent:.2f}% when moving from Kaggle-only to recent-only training.")
    findings.append(
        "All tracks were evaluated on the same recent holdout window to isolate the effect of training data volume and recency."
    )

    report = {
        "study": {
            "name": "kaggle_vs_full_data_volume",
            "description": "Compare less-data vs more-data training using the same model family and same recent holdout.",
            "test_days": int(args.test_days),
            "recent_train_days": int(args.recent_train_days),
            "test_window_start": str(test_start.date()),
            "test_window_end": str(full.loc[test_mask, "date"].max().date()),
            "recent_window_start": str(recent_start.date()),
            "recent_window_end": str((test_start - pd.Timedelta(days=1)).date()),
            "high_price_threshold": float(args.high_price_threshold),
            "kaggle_features_path": args.kaggle_features,
            "aemo_compatible_features_path": args.aemo_compatible_features,
        },
        "dataset": {
            "rows_total_after_merge": int(len(full)),
            "rows_from_kaggle": int((full["source"] == "kaggle").sum()),
            "rows_from_aemo": int((full["source"] == "aemo_harmonized").sum()),
            "dropped_for_lag_rows": int(dropped_for_lag),
            "min_date": str(full["date"].min().date()),
            "max_date": str(full["date"].max().date()),
        },
        "model_family": {
            "demand_model": "GradientBoostingRegressor(n_estimators=700, learning_rate=0.03, max_depth=3)",
            "rrp_model": "RandomForestRegressor(n_estimators=1000, max_depth=14, max_features='sqrt')",
            "high_price_model": "GradientBoostingClassifier(default_params)",
        },
        "tracks": tracks,
        "comparison": comparison,
        "high_level_findings": findings,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"saved: {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
