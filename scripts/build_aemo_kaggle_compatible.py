#!/usr/bin/env python3
"""Build a Kaggle-compatible daily feature table from AEMO VIC1 5-minute dispatch.

This script harmonizes naming, meaning, and units so AEMO-derived features can be
used with the Kaggle-modeling pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


PUBLIC_HOLIDAYS_ICS_URL = "https://www.vic.gov.au/sites/default/files/2026-01/Victorian-public-holiday-dates.ics"
SCHOOL_TERMS_ICS_URL = "https://www.vic.gov.au/sites/default/files/2021-12/Victorian-school-term-dates.ics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Kaggle-compatible daily features from AEMO VIC1 5-minute data."
    )
    parser.add_argument(
        "--aemo-5min",
        default="data/processed/aemo_vic1_dispatch_5min.parquet",
        help="Path to parsed AEMO 5-minute data (.parquet or .csv).",
    )
    parser.add_argument(
        "--out",
        default="data/processed/features/aemo_kaggle_compatible_features.parquet",
        help="Output Kaggle-compatible feature table (.parquet or .csv).",
    )
    parser.add_argument(
        "--summary-out",
        default="data/processed/features/aemo_kaggle_compatible_summary.json",
        help="Output summary JSON path.",
    )
    parser.add_argument(
        "--latitude",
        type=float,
        default=-37.8136,
        help="Latitude for weather enrichment (default: Melbourne CBD).",
    )
    parser.add_argument(
        "--longitude",
        type=float,
        default=144.9631,
        help="Longitude for weather enrichment (default: Melbourne CBD).",
    )
    parser.add_argument(
        "--timezone",
        default="Australia/Melbourne",
        help="Timezone passed to Open-Meteo daily API.",
    )
    parser.add_argument(
        "--public-holidays-ics-url",
        default=PUBLIC_HOLIDAYS_ICS_URL,
        help="Victorian public holidays iCal URL.",
    )
    parser.add_argument(
        "--school-terms-ics-url",
        default=SCHOOL_TERMS_ICS_URL,
        help="Victorian school terms iCal URL.",
    )
    parser.add_argument(
        "--school-day-unknown-policy",
        default="weekday_non_holiday",
        choices=["weekday_non_holiday", "zero"],
        help=(
            "How to set school_day when date is outside available school-term ranges. "
            "'weekday_non_holiday' treats Mon-Fri non-holiday as school day; 'zero' marks unknown as 0."
        ),
    )
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported table extension: {path}")


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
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


def weighted_avg(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna()
    if int(mask.sum()) == 0:
        return float("nan")
    v = values[mask].astype(float)
    w = weights[mask].astype(float)
    wsum = float(w.sum())
    if wsum == 0:
        return float(v.mean())
    return float((v * w).sum() / wsum)


def build_aemo_daily_core(aemo_5min: pd.DataFrame) -> pd.DataFrame:
    a = aemo_5min.copy()
    a["settlementdate"] = pd.to_datetime(a["settlementdate"])
    a = a.sort_values("settlementdate")
    a["date"] = a["settlementdate"].dt.floor("D")
    a["demand_mwh_interval"] = a["totaldemand_mw"] * (5.0 / 60.0)

    def day_agg(group: pd.DataFrame) -> pd.Series:
        demand_interval = group["demand_mwh_interval"]
        rrp = group["rrp"]
        pos_mask = rrp > 0
        neg_mask = rrp < 0
        pos_demand = float(demand_interval[pos_mask].sum())
        neg_demand = float(demand_interval[neg_mask].sum())
        return pd.Series(
            {
                "demand": float(demand_interval.sum()),
                "RRP": weighted_avg(rrp, demand_interval),
                "demand_pos_RRP": pos_demand,
                "RRP_positive": weighted_avg(rrp[pos_mask], demand_interval[pos_mask]),
                "demand_neg_RRP": neg_demand,
                "RRP_negative": weighted_avg(rrp[neg_mask], demand_interval[neg_mask]),
                "frac_at_neg_RRP": float(neg_mask.mean()),
                "intervals": int(group["settlementdate"].count()),
            }
        )

    daily = a.groupby("date", as_index=False).apply(day_agg, include_groups=False).reset_index(drop=True)
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def fetch_json(url: str) -> dict[str, Any]:
    with urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_weather_daily(
    start_date: date,
    end_date: date,
    latitude: float,
    longitude: float,
    timezone: str,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_min,temperature_2m_max,rain_sum,shortwave_radiation_sum",
        "timezone": timezone,
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(params)
    payload = fetch_json(url)
    daily = payload.get("daily", {})
    units = payload.get("daily_units", {})

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(daily.get("time", [])),
            "min_temperature": daily.get("temperature_2m_min", []),
            "max_temperature": daily.get("temperature_2m_max", []),
            "rainfall": daily.get("rain_sum", []),
            "solar_exposure": daily.get("shortwave_radiation_sum", []),
        }
    )
    frame.attrs["weather_units"] = {
        "min_temperature": units.get("temperature_2m_min"),
        "max_temperature": units.get("temperature_2m_max"),
        "rainfall": units.get("rain_sum"),
        "solar_exposure": units.get("shortwave_radiation_sum"),
    }
    return frame


def unfold_ical_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        if raw.startswith((" ", "\t")) and lines:
            lines[-1] += raw[1:]
        else:
            lines.append(raw.strip())
    return lines


def parse_ical_events(text: str) -> list[dict[str, str]]:
    lines = unfold_ical_lines(text)
    events: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for line in lines:
        if line == "BEGIN:VEVENT":
            current = {}
            continue
        if line == "END:VEVENT":
            if current:
                events.append(current)
            current = None
            continue
        if current is None or ":" not in line:
            continue
        key_raw, value = line.split(":", 1)
        key = key_raw.split(";", 1)[0]
        if key in {"DTSTART", "DTEND", "SUMMARY"}:
            current[key] = value
    return events


def parse_ical_date(raw: str) -> date:
    value = raw.strip()
    if len(value) >= 8 and value[:8].isdigit():
        return datetime.strptime(value[:8], "%Y%m%d").date()
    raise ValueError(f"Unsupported iCal date value: {raw}")


def fetch_text(url: str) -> str:
    with urlopen(url, timeout=120) as response:
        return response.read().decode("utf-8", errors="ignore")


def build_public_holiday_set(ics_url: str) -> set[date]:
    events = parse_ical_events(fetch_text(ics_url))
    holidays: set[date] = set()
    for event in events:
        if "DTSTART" not in event:
            continue
        start = parse_ical_date(event["DTSTART"])
        end_exclusive = parse_ical_date(event.get("DTEND", event["DTSTART"])) + timedelta(days=0)
        if end_exclusive <= start:
            end_exclusive = start + timedelta(days=1)
        cursor = start
        while cursor < end_exclusive:
            holidays.add(cursor)
            cursor += timedelta(days=1)
    return holidays


def build_school_term_ranges(ics_url: str) -> list[tuple[date, date]]:
    events = parse_ical_events(fetch_text(ics_url))
    starts: dict[tuple[int, int], list[tuple[date, bool]]] = {}
    ends: dict[tuple[int, int], list[date]] = {}

    for event in events:
        summary = event.get("SUMMARY", "")
        dtstart = event.get("DTSTART")
        if not dtstart:
            continue
        event_date = parse_ical_date(dtstart)
        m_start = re.search(r"Term\s+([1-4])\s+starts", summary, flags=re.IGNORECASE)
        m_end = re.search(r"Term\s+([1-4])\s+ends", summary, flags=re.IGNORECASE)
        if m_start:
            term = int(m_start.group(1))
            key = (event_date.year, term)
            is_government = "government schools" in summary.lower()
            starts.setdefault(key, []).append((event_date, is_government))
        if m_end:
            term = int(m_end.group(1))
            key = (event_date.year, term)
            ends.setdefault(key, []).append(event_date)

    ranges: list[tuple[date, date]] = []
    for key, start_candidates in starts.items():
        end_candidates = ends.get(key, [])
        if not end_candidates:
            continue
        government_starts = [d for d, is_government in start_candidates if is_government]
        if government_starts:
            start_date = min(government_starts)
        else:
            start_date = min(d for d, _ in start_candidates)
        end_date = max(end_candidates)
        if end_date >= start_date:
            ranges.append((start_date, end_date))

    return sorted(ranges, key=lambda x: x[0])


def is_in_term(target: date, term_ranges: list[tuple[date, date]]) -> bool:
    for start, end in term_ranges:
        if start <= target <= end:
            return True
    return False


def school_day_flag(
    target: date,
    term_ranges: list[tuple[date, date]],
    public_holidays: set[date],
    unknown_policy: str,
) -> int:
    if target.weekday() >= 5:
        return 0
    if target in public_holidays:
        return 0
    if not term_ranges:
        return 1 if unknown_policy == "weekday_non_holiday" else 0

    start_bound = min(start for start, _ in term_ranges)
    end_bound = max(end for _, end in term_ranges)

    if target < start_bound or target > end_bound:
        return 1 if unknown_policy == "weekday_non_holiday" else 0

    return int(is_in_term(target, term_ranges))


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix in {".parquet", ".pq"}:
        df.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported output extension: {path}")


def main() -> None:
    args = parse_args()
    aemo_path = Path(args.aemo_5min)
    out_path = Path(args.out)
    summary_path = Path(args.summary_out)

    aemo_5min = read_table(aemo_path)
    daily = build_aemo_daily_core(aemo_5min)
    if daily.empty:
        raise RuntimeError("No daily rows were built from AEMO input.")

    start = daily["date"].min().date()
    end = daily["date"].max().date()

    weather = fetch_weather_daily(
        start_date=start,
        end_date=end,
        latitude=args.latitude,
        longitude=args.longitude,
        timezone=args.timezone,
    )
    merged = daily.merge(weather, on="date", how="left")

    public_holidays = build_public_holiday_set(args.public_holidays_ics_url)
    school_term_ranges = build_school_term_ranges(args.school_terms_ics_url)

    merged["holiday"] = merged["date"].dt.date.apply(lambda d: int(d in public_holidays))
    merged["school_day"] = merged["date"].dt.date.apply(
        lambda d: school_day_flag(
            target=d,
            term_ranges=school_term_ranges,
            public_holidays=public_holidays,
            unknown_policy=args.school_day_unknown_policy,
        )
    )

    merged = add_time_features(merged, "date")
    merged = add_lag_and_rolling_features(merged, ["demand", "RRP"], "date")
    merged = merged.sort_values("date").reset_index(drop=True)

    kaggle_order = [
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
        "day_of_week",
        "month",
        "week_of_year",
        "is_weekend",
        "demand_lag_1",
        "demand_lag_7",
        "demand_roll_mean_7",
        "demand_roll_std_7",
        "RRP_lag_1",
        "RRP_lag_7",
        "RRP_roll_mean_7",
        "RRP_roll_std_7",
        "intervals",
    ]
    for col in kaggle_order:
        if col not in merged.columns:
            merged[col] = np.nan
    merged = merged[kaggle_order]

    save_table(merged, out_path)

    missing_counts = {col: int(merged[col].isna().sum()) for col in merged.columns}
    summary = {
        "input_path": str(aemo_path),
        "output_path": str(out_path),
        "rows": int(len(merged)),
        "min_date": str(merged["date"].min().date()),
        "max_date": str(merged["date"].max().date()),
        "school_day_unknown_policy": args.school_day_unknown_policy,
        "earliest_school_term_start": (
            str(min(start for start, _ in school_term_ranges)) if school_term_ranges else None
        ),
        "latest_school_term_end": (
            str(max(end for _, end in school_term_ranges)) if school_term_ranges else None
        ),
        "dates_with_full_288_intervals": int((merged["intervals"] == 288).sum()),
        "public_holiday_dates_loaded": int(len(public_holidays)),
        "school_term_ranges_loaded": int(len(school_term_ranges)),
        "missing_by_column": missing_counts,
        "weather_source": {
            "api": "Open-Meteo Historical Weather API",
            "latitude": args.latitude,
            "longitude": args.longitude,
            "timezone": args.timezone,
        },
        "calendar_sources": {
            "public_holidays_ics_url": args.public_holidays_ics_url,
            "school_terms_ics_url": args.school_terms_ics_url,
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"saved: {out_path}")
    print(f"saved: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
