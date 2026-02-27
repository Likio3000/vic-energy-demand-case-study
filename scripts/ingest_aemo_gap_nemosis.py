#!/usr/bin/env python3
"""Build AEMO VIC1 5-minute dispatch table for historical gap using nemosis.

Target use-case: fill the period between Kaggle end and recent NEMWeb dispatch archive.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def parse_iso_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest historical AEMO dispatch gap using nemosis.")
    parser.add_argument("--start-date", default="2020-10-07", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default="2025-02-09", help="End date (YYYY-MM-DD).")
    parser.add_argument("--region", default="VIC1", help="NEM region id, default VIC1.")
    parser.add_argument(
        "--raw-cache-dir",
        default="data/raw/aemo/nemosis_cache",
        help="Cache directory for nemosis downloaded MMSDM source files.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/aemo_vic1_dispatch_5min_gap.parquet",
        help="Output file (.parquet or .csv).",
    )
    parser.add_argument(
        "--summary-out",
        default="data/processed/aemo_vic1_dispatch_5min_gap_summary.json",
        help="Summary JSON output path.",
    )
    return parser.parse_args()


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
    start_dt = parse_iso_date(args.start_date)
    end_dt = parse_iso_date(args.end_date)
    if end_dt < start_dt:
        raise ValueError("--end-date must be on or after --start-date")

    try:
        from nemosis import dynamic_data_compiler
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("nemosis is required. Install with `pip install nemosis`.") from exc

    cache_dir = Path(args.raw_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    start_nemosis = start_dt.strftime("%Y/%m/%d 00:00:00")
    end_nemosis = end_dt.strftime("%Y/%m/%d 23:59:59")

    print("downloading DISPATCHPRICE ...")
    price = dynamic_data_compiler(
        start_time=start_nemosis,
        end_time=end_nemosis,
        table_name="DISPATCHPRICE",
        raw_data_location=str(cache_dir),
        select_columns=["SETTLEMENTDATE", "REGIONID", "RRP"],
    )
    print("downloading DISPATCHREGIONSUM ...")
    demand = dynamic_data_compiler(
        start_time=start_nemosis,
        end_time=end_nemosis,
        table_name="DISPATCHREGIONSUM",
        raw_data_location=str(cache_dir),
        select_columns=["SETTLEMENTDATE", "REGIONID", "TOTALDEMAND"],
    )

    price = price[price["REGIONID"] == args.region].copy()
    demand = demand[demand["REGIONID"] == args.region].copy()

    merged = price.merge(
        demand,
        on=["SETTLEMENTDATE", "REGIONID"],
        how="inner",
        suffixes=("_price", "_demand"),
    )
    merged["SETTLEMENTDATE"] = pd.to_datetime(merged["SETTLEMENTDATE"])
    merged = merged.rename(
        columns={
            "SETTLEMENTDATE": "settlementdate",
            "REGIONID": "regionid",
            "RRP": "rrp",
            "TOTALDEMAND": "totaldemand_mw",
        }
    )
    merged = merged[["settlementdate", "regionid", "rrp", "totaldemand_mw"]]
    merged = merged.sort_values(["settlementdate", "regionid"]).drop_duplicates(
        subset=["settlementdate", "regionid"], keep="last"
    )
    merged.reset_index(drop=True, inplace=True)

    out_path = Path(args.out)
    save_table(merged, out_path)

    per_day = merged.assign(date=merged["settlementdate"].dt.floor("D")).groupby("date").size()
    summary = {
        "start_date": args.start_date,
        "end_date": args.end_date,
        "region": args.region,
        "rows": int(len(merged)),
        "min_ts": str(merged["settlementdate"].min()),
        "max_ts": str(merged["settlementdate"].max()),
        "missing_rrp": int(merged["rrp"].isna().sum()),
        "missing_totaldemand_mw": int(merged["totaldemand_mw"].isna().sum()),
        "days": int(per_day.shape[0]),
        "rows_per_day_min": int(per_day.min()) if len(per_day) else None,
        "rows_per_day_max": int(per_day.max()) if len(per_day) else None,
        "output_path": str(out_path),
        "nemosis_cache_dir": str(cache_dir),
    }

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"saved: {out_path}")
    print(f"saved: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
