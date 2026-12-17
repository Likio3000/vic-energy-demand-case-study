# VIC Energy Demand Case Study Runbook

Current scope: **Kaggle-only**. AEMO steps are retained for reference but parked.

## Current Kaggle workflow

For a quick check on synthetic data, use the [one-command demo](../README.md#quick-start). For the full benchmark, start at the repository root in a Python environment with pandas, NumPy, scikit-learn and a Parquet engine such as PyArrow. Supply the Kaggle daily CSV at `data/raw/kaggle/vic_electricity_daily.csv`.

The Kaggle input has one observation per calendar day. Repeating a day would give it extra weight in rolling features. Both the CSV feature builder and the benchmark's Parquet reader reject a repeated day, even when the values agree. If this happens, reconcile the two source readings for the date reported before rerunning.

The combined command-line builder expects both sources. For a Kaggle-only build, use its daily feature function directly:

```bash
python - <<'PYTHON'
from pathlib import Path
from scripts.build_features import build_kaggle_daily

out = Path("data/processed/features/kaggle_daily_features.parquet")
out.parent.mkdir(parents=True, exist_ok=True)
build_kaggle_daily(Path("data/raw/kaggle/vic_electricity_daily.csv")).to_parquet(out, index=False)
PYTHON
python scripts/train_kaggle_benchmarks.py
```

### How many days did the demand benchmark score?

In `kaggle_model_metrics.json`, `dataset.rows` counts rows after lag filtering.
`tasks.demand_next_day.rows_used` counts those with a target and all required inputs.
Only `test_rows` contribute to the reported test MAE for both the model and the baseline.
The split dates refer to the day the forecast is made.

The [synthetic check](../tests/test_kaggle_evaluation_coverage.py) scores 26 forecasts
over 29 test days from 21 April to 19 May 2025. The missing 10 May also removes
the target for 9 May. Missing rainfall on 14 May rules out that day's forecast,
but its demand reading still counts as the target for 13 May.

Filtering happens before the split. With complete readings the same example would
score 27 forecasts starting on 23 April. Check dates as well as counts before
comparing errors across runs.

```bash
python -m unittest discover -s tests -p test_kaggle_evaluation_coverage.py
```

## Paused AEMO and combined workflows

The commands below document the earlier workflow for users who already have its inputs. The public demo has no dependency on AEMO data.

## 2) Ingest AEMO dispatch archive

```bash
python scripts/ingest_aemo_dispatch.py \
  --start-date 2025-12-01 \
  --end-date 2026-02-18 \
  --region VIC1 \
  --out data/processed/aemo_vic1_dispatch_5min.parquet
```

## 3) Build daily features

```bash
python scripts/build_features.py \
  --kaggle-csv data/raw/kaggle/vic_electricity_daily.csv \
  --aemo-5min data/processed/aemo_vic1_dispatch_5min.parquet \
  --out-dir data/processed/features
```

## 4) Train baselines

```bash
python scripts/train_baselines.py \
  --aemo-features data/processed/features/aemo_daily_features.parquet \
  --out data/processed/model_metrics.json
```

## 4b) Train Kaggle-first benchmark track

```bash
python scripts/train_kaggle_benchmarks.py \
  --kaggle-features data/processed/features/kaggle_daily_features.parquet \
  --out data/processed/kaggle_model_metrics.json
```

## 5) Launch dashboard

```bash
streamlit run app.py
```

## Key outputs

- `data/processed/aemo_vic1_dispatch_5min.parquet`
- `data/processed/features/aemo_daily_features.parquet`
- `data/processed/features/kaggle_daily_features.parquet`
- `data/processed/model_metrics.json`
- `data/processed/kaggle_model_metrics.json`
