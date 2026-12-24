#!/usr/bin/env python3
"""Build daily rollups and model-ready features for the VIC Energy Demand Case Study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily features from raw datasets.")
    parser.add_argument(
        "--kaggle-csv",
        default="data/raw/kaggle/vic_electricity_daily.csv",
        help="Path to Kaggle daily CSV.",
    )
    parser.add_argument(
        "--aemo-5min",
        default="data/processed/aemo_vic1_dispatch_5min.parquet",
        help="Path to parsed AEMO 5-minute data (.parquet or .csv).",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed/features",
        help="Output directory for feature tables and summary.",
    )
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file extension for {path}")


def check_unique_kaggle_days(dates: pd.Series) -> None:
    days = dates.dt.normalize()
    repeated = days[days.duplicated()]
    if not repeated.empty:
        raise ValueError(
            f"Duplicate Kaggle daily date: {repeated.iloc[0].date()}. "
            "Expected one observation per calendar day."
        )


def add_time_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out["day_of_week"] = out[date_col].dt.dayofweek
    out["month"] = out[date_col].dt.month
    out["week_of_year"] = out[date_col].dt.isocalendar().week.astype(int)
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame, target_cols: list[str], date_col: str = "date"
) -> pd.DataFrame:
    out = df.sort_values(date_col).copy()
    for col in target_cols:
        out[f"{col}_lag_1"] = out[col].shift(1)
        out[f"{col}_lag_7"] = out[col].shift(7)
        out[f"{col}_roll_mean_7"] = out[col].rolling(window=7, min_periods=3).mean()
        out[f"{col}_roll_std_7"] = out[col].rolling(window=7, min_periods=3).std()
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


def check_kaggle_csv_width(path: Path) -> None:
    # pandas can pad short rows or interpret an extra leading field as an index.
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        width = None
        for row in rows:
            if not row or (len(row) == 1 and row[0].isspace()):
                continue
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError(
                    f"Kaggle CSV record ending on line {rows.line_num}: "
                    f"expected {width} fields, got {len(row)}."
                )


def build_kaggle_daily(kaggle_csv: Path) -> pd.DataFrame:
    if str(kaggle_csv).lower().endswith(".csv") and Path(kaggle_csv).is_file():
        check_kaggle_csv_width(Path(kaggle_csv))
    k = pd.read_csv(kaggle_csv, parse_dates=["date"]).sort_values("date")
    k["school_day"] = (k["school_day"].astype(str).str.upper() == "Y").astype(int)
    k["holiday"] = (k["holiday"].astype(str).str.upper() == "Y").astype(int)
    keep_cols = [
        "date",
        "demand",
        "RRP",
        "demand_pos_RRP",
        "RRP_positive",
        "demand_neg_RRP",
        "RRP_negative",
        "frac_at_neg_RRP",
        "min_temperature",
        "max_temperature",
        "solar_exposure",
        "rainfall",
        "school_day",
        "holiday",
    ]
    k = k[keep_cols].copy()
    k = add_time_features(k, "date")
    check_unique_kaggle_days(k["date"])
    k = add_lag_and_rolling_features(k, ["demand", "RRP"], "date")
    return k


def build_aemo_daily(aemo_5min: Path) -> pd.DataFrame:
    a = read_table(aemo_5min).copy()
    a["settlementdate"] = pd.to_datetime(a["settlementdate"])
    a = a.sort_values("settlementdate")
    a["date"] = a["settlementdate"].dt.floor("D")
    a["demand_mwh_interval"] = a["totaldemand_mw"] * (5.0 / 60.0)

    daily = (
        a.groupby("date", as_index=False)
        .agg(
            demand_mwh=("demand_mwh_interval", "sum"),
            mean_rrp=("rrp", "mean"),
            weighted_rrp=(
                "rrp",
                lambda s: (
                    (s * a.loc[s.index, "demand_mwh_interval"]).sum()
                    / a.loc[s.index, "demand_mwh_interval"].sum()
                ),
            ),
            max_rrp=("rrp", "max"),
            min_rrp=("rrp", "min"),
            neg_price_share=("rrp", lambda s: float((s < 0).mean())),
            max_totaldemand_mw=("totaldemand_mw", "max"),
            min_totaldemand_mw=("totaldemand_mw", "min"),
            avg_totaldemand_mw=("totaldemand_mw", "mean"),
            intervals=("settlementdate", "count"),
        )
        .sort_values("date")
    )
    daily = add_time_features(daily, "date")
    daily = add_lag_and_rolling_features(daily, ["demand_mwh", "weighted_rrp"], "date")
    daily["next_day_demand_mwh"] = next_day_series(daily, "demand_mwh", "date")
    daily["next_day_weighted_rrp"] = next_day_series(daily, "weighted_rrp", "date")
    daily["next_day_intervals"] = next_day_series(daily, "intervals", "date")
    daily["next_day_price_spike"] = next_day_binary_label(daily, "max_rrp", 300, "date")
    return daily


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    kaggle = build_kaggle_daily(Path(args.kaggle_csv))
    aemo = build_aemo_daily(Path(args.aemo_5min))

    kaggle_path = out_dir / "kaggle_daily_features.parquet"
    aemo_path = out_dir / "aemo_daily_features.parquet"
    kaggle.to_parquet(kaggle_path, index=False)
    aemo.to_parquet(aemo_path, index=False)

    summary = {
        "kaggle_rows": int(len(kaggle)),
        "kaggle_min_date": str(kaggle["date"].min().date()),
        "kaggle_max_date": str(kaggle["date"].max().date()),
        "aemo_rows": int(len(aemo)),
        "aemo_min_date": str(aemo["date"].min().date()),
        "aemo_max_date": str(aemo["date"].max().date()),
        "aemo_days_with_full_288_intervals": int((aemo["intervals"] == 288).sum()),
        "paths": {
            "kaggle_daily_features": str(kaggle_path),
            "aemo_daily_features": str(aemo_path),
        },
    }

    summary_path = out_dir / "feature_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"saved: {kaggle_path}")
    print(f"saved: {aemo_path}")
    print(f"saved: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
