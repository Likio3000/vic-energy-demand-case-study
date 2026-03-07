#!/usr/bin/env python3
"""Train Kaggle models and predict next-day Victoria demand/price on latest live row."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict next-day VIC demand/price using latest compatible daily row.")
    parser.add_argument(
        "--kaggle-features",
        default="data/processed/features/kaggle_daily_features.parquet",
        help="Path to Kaggle daily features parquet.",
    )
    parser.add_argument(
        "--live-features",
        default="data/processed/features/aemo_kaggle_compatible_features.parquet",
        help="Path to AEMO Kaggle-compatible daily features parquet.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/latest_vic_predictions.json",
        help="Output JSON path for latest prediction.",
    )
    parser.add_argument(
        "--high-price-threshold",
        type=float,
        default=100.0,
        help="AUD/MWh threshold defining a high-price day.",
    )
    return parser.parse_args()


def drop_lag_warmup_rows(df: pd.DataFrame) -> pd.DataFrame:
    lag_cols = [
        "demand_lag_1",
        "demand_lag_7",
        "demand_roll_mean_7",
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
    ]
    return df.dropna(subset=lag_cols).copy()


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


def build_models() -> tuple[Any, Any, Any]:
    demand_model = GradientBoostingRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42,
    )
    price_model = RandomForestRegressor(
        n_estimators=1000,
        max_depth=14,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    spike_model = GradientBoostingClassifier(random_state=42)
    return demand_model, price_model, spike_model


def main() -> None:
    args = parse_args()
    kaggle = pd.read_parquet(args.kaggle_features).sort_values("date").copy()
    kaggle["date"] = pd.to_datetime(kaggle["date"])
    kaggle = drop_lag_warmup_rows(kaggle)

    kaggle["next_day_demand"] = next_day_series(kaggle, "demand", "date")
    kaggle["next_day_RRP"] = next_day_series(kaggle, "RRP", "date")
    kaggle["next_day_high_price"] = next_day_binary_label(
        kaggle,
        value_col="RRP",
        threshold=args.high_price_threshold,
        date_col="date",
    )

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

    demand_train = kaggle.dropna(subset=demand_features + ["next_day_demand"])
    price_train = kaggle.dropna(subset=price_features + ["next_day_RRP"])
    spike_train = kaggle.dropna(subset=spike_features + ["next_day_high_price"]).copy()
    spike_train["next_day_high_price"] = spike_train["next_day_high_price"].astype(int)

    demand_model, price_model, spike_model = build_models()
    demand_model.fit(demand_train[demand_features], demand_train["next_day_demand"])
    price_model.fit(price_train[price_features], price_train["next_day_RRP"])
    spike_model.fit(spike_train[spike_features], spike_train["next_day_high_price"])

    live = pd.read_parquet(args.live_features).sort_values("date").copy()
    live["date"] = pd.to_datetime(live["date"])
    live = drop_lag_warmup_rows(live)
    live = filter_complete_days(live)

    required_live_cols = sorted(set(demand_features + price_features + spike_features))
    live_ready = live.dropna(subset=required_live_cols).copy()
    if live_ready.empty:
        raise RuntimeError("No complete live rows have full features for prediction.")

    latest = live_ready.iloc[-1]
    latest_date = latest["date"]
    next_date = latest_date + timedelta(days=1)

    x_demand = latest[demand_features].to_frame().T
    x_price = latest[price_features].to_frame().T
    x_spike = latest[spike_features].to_frame().T

    pred_demand = float(demand_model.predict(x_demand)[0])
    pred_rrp = float(price_model.predict(x_price)[0])
    pred_high_prob = float(spike_model.predict_proba(x_spike)[0][1])
    pred_high_label = int(pred_high_prob >= 0.5)
    implied_high_from_rrp = int(pred_rrp >= args.high_price_threshold)

    payload = {
        "as_of_date": str(latest_date.date()),
        "predicted_for_date": str(next_date.date()),
        "predictions": {
            "next_day_demand_mwh": pred_demand,
            "next_day_RRP_aud_per_mwh": pred_rrp,
            "next_day_high_price_probability": pred_high_prob,
            "next_day_high_price_label_threshold_0_5": pred_high_label,
            "next_day_high_price_label_from_rrp_threshold": implied_high_from_rrp,
        },
        "high_price_threshold_aud_per_mwh": args.high_price_threshold,
        "live_feature_row_date_range": {
            "min_date": str(live_ready["date"].min().date()),
            "max_date": str(live_ready["date"].max().date()),
            "rows_ready": int(len(live_ready)),
        },
        "training_rows": {
            "demand": int(len(demand_train)),
            "rrp": int(len(price_train)),
            "high_price": int(len(spike_train)),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"saved: {out_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
