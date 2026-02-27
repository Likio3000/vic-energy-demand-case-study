#!/usr/bin/env python3
"""Profile Kaggle VIC daily data and AEMO dispatch archives.

This script generates an inspection summary JSON so planning decisions can be
based on real observed data quality and coverage.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import pandas as pd
import requests


def parse_iso_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def profile_kaggle_csv(path: Path) -> dict[str, Any]:
    df = pd.read_csv(path, parse_dates=["date"])
    return {
        "path": str(path),
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "min_date": str(df["date"].min().date()),
        "max_date": str(df["date"].max().date()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "null_counts": {c: int(v) for c, v in df.isna().sum().items()},
        "rrp_min": float(df["RRP"].min()),
        "rrp_max": float(df["RRP"].max()),
        "demand_min": float(df["demand"].min()),
        "demand_max": float(df["demand"].max()),
    }


def parse_archive_dispatch_day(day: date, region: str) -> pd.DataFrame:
    ymd = day.strftime("%Y%m%d")
    url = (
        "https://nemweb.com.au/Reports/ARCHIVE/Dispatch_Reports/"
        f"PUBLIC_DISPATCH_{ymd}.zip"
    )
    with urlopen(url, timeout=120) as response:
        outer_bytes = response.read()

    records = []
    with zipfile.ZipFile(io.BytesIO(outer_bytes)) as outer:
        for inner_name in sorted(outer.namelist()):
            inner_zip_bytes = outer.read(inner_name)
            with zipfile.ZipFile(io.BytesIO(inner_zip_bytes)) as inner:
                csv_name = inner.namelist()[0]
                text = inner.read(csv_name).decode("latin1", errors="ignore")
                for line in text.splitlines():
                    if not line.startswith("D,DREGION"):
                        continue
                    parts = line.split(",")
                    if len(parts) <= 13 or parts[6] != region:
                        continue
                    records.append(
                        (
                            parts[4].strip('"'),
                            float(parts[8]) if parts[8] else None,
                            float(parts[13]) if parts[13] else None,
                        )
                    )

    frame = pd.DataFrame(
        records, columns=["settlementdate", "rrp", "totaldemand_mw"]
    )
    frame["settlementdate"] = pd.to_datetime(
        frame["settlementdate"], format="%Y/%m/%d %H:%M:%S"
    )
    return frame


def profile_aemo_range(start: date, end: date, region: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    failures: list[dict[str, str]] = []
    frames: list[pd.DataFrame] = []

    for idx in range((end - start).days + 1):
        day = start + timedelta(days=idx)
        try:
            frames.append(parse_archive_dispatch_day(day, region))
        except Exception as exc:  # pragma: no cover - network-dependent
            failures.append({"day": day.isoformat(), "error": str(exc)})

    if not frames:
        return {"error": "no archive frames parsed"}, failures

    aemo = pd.concat(frames, ignore_index=True).sort_values("settlementdate")
    aemo["date_utc"] = aemo["settlementdate"].dt.date

    summary: dict[str, Any] = {
        "rows": int(len(aemo)),
        "min_ts": str(aemo["settlementdate"].min()),
        "max_ts": str(aemo["settlementdate"].max()),
        "duplicate_ts": int(aemo["settlementdate"].duplicated().sum()),
        "missing_rrp": int(aemo["rrp"].isna().sum()),
        "missing_totaldemand_mw": int(aemo["totaldemand_mw"].isna().sum()),
        "rows_per_day_min": int(aemo.groupby("date_utc").size().min()),
        "rows_per_day_max": int(aemo.groupby("date_utc").size().max()),
    }

    # Convert 5-minute MW observations to interval MWh to align with daily views.
    aemo["demand_mwh_interval"] = aemo["totaldemand_mw"] * (5.0 / 60.0)
    daily = (
        aemo.groupby("date_utc", as_index=False)
        .agg(
            demand_mwh=("demand_mwh_interval", "sum"),
            mean_rrp=("rrp", "mean"),
            weighted_rrp=(
                "rrp",
                lambda series: (
                    (series * aemo.loc[series.index, "demand_mwh_interval"]).sum()
                    / aemo.loc[series.index, "demand_mwh_interval"].sum()
                ),
            ),
            neg_price_frac=("rrp", lambda series: float((series < 0).mean())),
        )
    )
    sample = daily.head(3).copy()
    sample["date_utc"] = sample["date_utc"].astype(str)
    summary["daily_rollup"] = {
        "rows": int(len(daily)),
        "min_date": str(daily["date_utc"].min()),
        "max_date": str(daily["date_utc"].max()),
        "sample": sample.to_dict(orient="records"),
    }
    return summary, failures


def fetch_coverage() -> dict[str, Any]:
    coverage: dict[str, Any] = {}

    try:
        html = requests.get(
            "https://nemweb.com.au/Reports/ARCHIVE/Dispatch_Reports/",
            timeout=60,
        ).text
        vals = sorted(set(re.findall(r"PUBLIC_DISPATCH_(\d{8})\.zip", html)))
        if vals:
            coverage["aemo_archive_dispatch_coverage"] = {
                "earliest": vals[0],
                "latest": vals[-1],
                "days_listed": len(vals),
            }
    except Exception as exc:  # pragma: no cover - network-dependent
        coverage["aemo_archive_dispatch_coverage"] = {"error": str(exc)}

    try:
        html = requests.get(
            "https://nemweb.com.au/Reports/CURRENT/Dispatch_Reports/",
            timeout=60,
        ).text
        vals = sorted(
            set(
                re.findall(
                    r"PUBLIC_DISPATCH_(\d{12})_\d{14}_LEGACY\.zip",
                    html,
                )
            )
        )
        if vals:
            coverage["aemo_current_dispatch_coverage"] = {
                "earliest": vals[0],
                "latest": vals[-1],
                "files_listed": len(vals),
            }
    except Exception as exc:  # pragma: no cover - network-dependent
        coverage["aemo_current_dispatch_coverage"] = {"error": str(exc)}

    return coverage


def fetch_kaggle_metadata() -> dict[str, Any]:
    try:
        meta = requests.get(
            "https://www.kaggle.com/api/v1/datasets/view/"
            "aramacus/electricity-demand-in-victoria-australia",
            timeout=60,
        ).json()
        return {
            "ref": meta.get("ref"),
            "title": meta.get("title"),
            "lastUpdated": meta.get("lastUpdated"),
            "licenseName": meta.get("licenseName"),
            "downloadCount": meta.get("downloadCount"),
        }
    except Exception as exc:  # pragma: no cover - network-dependent
        return {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile energy project datasets.")
    parser.add_argument(
        "--kaggle-csv",
        default="data/raw/kaggle/vic_electricity_daily.csv",
        help="Path to the Kaggle CSV file.",
    )
    parser.add_argument(
        "--aemo-start",
        default="2026-02-12",
        help="AEMO archive start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--aemo-end",
        default="2026-02-18",
        help="AEMO archive end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--region",
        default="VIC1",
        help="AEMO region id to profile (default: VIC1).",
    )
    parser.add_argument(
        "--out",
        default="data/processed/inspection_summary.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    start = parse_iso_date(args.aemo_start)
    end = parse_iso_date(args.aemo_end)
    if end < start:
        raise ValueError("--aemo-end must be on or after --aemo-start")

    summary: dict[str, Any] = {}
    summary["kaggle"] = profile_kaggle_csv(Path(args.kaggle_csv))
    aemo_summary, failures = profile_aemo_range(start, end, args.region)
    summary["aemo_recent"] = aemo_summary
    summary["aemo_archive_failures"] = failures
    summary.update(fetch_coverage())
    summary["kaggle_meta"] = fetch_kaggle_metadata()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
