#!/usr/bin/env python3
"""Download and parse AEMO dispatch archive into a clean 5-minute dataset.

Output schema:
- settlementdate (datetime)
- regionid (str)
- rrp (float)
- totaldemand_mw (float)
- runno (int)
- source_day (date string, YYYY-MM-DD)
"""

from __future__ import annotations

import argparse
import io
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen

import pandas as pd


ARCHIVE_BASE = "https://nemweb.com.au/Reports/ARCHIVE/Dispatch_Reports/"


def parse_iso_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def date_range(start: date, end: date) -> Iterable[date]:
    for idx in range((end - start).days + 1):
        yield start + timedelta(days=idx)


def archive_url_for(day: date) -> str:
    return f"{ARCHIVE_BASE}PUBLIC_DISPATCH_{day.strftime('%Y%m%d')}.zip"


def download_archive(day: date, cache_dir: Path, force: bool = False) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"PUBLIC_DISPATCH_{day.strftime('%Y%m%d')}.zip"
    if out_path.exists() and not force:
        return out_path

    url = archive_url_for(day)
    with urlopen(url, timeout=120) as response:
        out_path.write_bytes(response.read())
    return out_path


def parse_dispatch_archive(path: Path, region: str, source_day: date) -> list[dict]:
    rows: list[dict] = []
    with zipfile.ZipFile(path) as outer:
        for inner_name in sorted(outer.namelist()):
            inner_zip_bytes = outer.read(inner_name)
            with zipfile.ZipFile(io.BytesIO(inner_zip_bytes)) as inner:
                csv_name = inner.namelist()[0]
                text = inner.read(csv_name).decode("latin1", errors="ignore")

                for line in text.splitlines():
                    if not line.startswith("D,DREGION"):
                        continue
                    parts = line.split(",")
                    # D,DREGION,,3,SETTLEMENTDATE,RUNNO,REGIONID,...,RRP,...,TOTALDEMAND,...
                    if len(parts) <= 13 or parts[6] != region:
                        continue
                    rows.append(
                        {
                            "settlementdate": parts[4].strip('"'),
                            "runno": int(parts[5]),
                            "regionid": parts[6],
                            "rrp": float(parts[8]) if parts[8] else None,
                            "totaldemand_mw": float(parts[13]) if parts[13] else None,
                            "source_day": source_day.isoformat(),
                        }
                    )
    return rows


def build_frame(records: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    frame["settlementdate"] = pd.to_datetime(
        frame["settlementdate"], format="%Y/%m/%d %H:%M:%S"
    )
    frame.sort_values(["settlementdate", "runno"], inplace=True)
    frame.drop_duplicates(subset=["settlementdate", "regionid"], keep="last", inplace=True)
    frame.sort_values("settlementdate", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    return frame


def save_frame(frame: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        frame.to_csv(out_path, index=False)
    elif out_path.suffix.lower() in {".parquet", ".pq"}:
        frame.to_parquet(out_path, index=False)
    else:
        raise ValueError("Output file must end with .parquet/.pq or .csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest AEMO dispatch archives.")
    parser.add_argument("--start-date", default="2026-02-09", help="YYYY-MM-DD")
    parser.add_argument("--end-date", default="2026-02-18", help="YYYY-MM-DD")
    parser.add_argument("--region", default="VIC1")
    parser.add_argument(
        "--cache-dir",
        default="data/raw/aemo/archive_dispatch",
        help="Where downloaded outer zip files are stored.",
    )
    parser.add_argument(
        "--out",
        default="data/processed/aemo_vic1_dispatch_5min.parquet",
        help="Output .parquet or .csv file.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download archives even if cached files exist.",
    )
    args = parser.parse_args()

    start = parse_iso_date(args.start_date)
    end = parse_iso_date(args.end_date)
    if end < start:
        raise ValueError("--end-date must be on or after --start-date")

    cache_dir = Path(args.cache_dir)
    all_records: list[dict] = []
    failures: list[tuple[str, str]] = []

    for day in date_range(start, end):
        try:
            zip_path = download_archive(day, cache_dir=cache_dir, force=args.force_download)
            all_records.extend(parse_dispatch_archive(zip_path, region=args.region, source_day=day))
            print(f"[ok] {day.isoformat()} parsed")
        except Exception as exc:  # pragma: no cover - network dependent
            failures.append((day.isoformat(), str(exc)))
            print(f"[warn] {day.isoformat()} failed: {exc}")

    frame = build_frame(all_records)
    if frame.empty:
        raise RuntimeError("No rows were parsed. Check dates/region/source availability.")

    save_frame(frame, Path(args.out))

    print("")
    print(f"rows: {len(frame):,}")
    print(f"min_ts: {frame['settlementdate'].min()}")
    print(f"max_ts: {frame['settlementdate'].max()}")
    print(f"missing_rrp: {int(frame['rrp'].isna().sum())}")
    print(f"missing_totaldemand_mw: {int(frame['totaldemand_mw'].isna().sum())}")
    print(f"failed_days: {len(failures)}")
    if failures:
        print("first_failure:", failures[0])
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
