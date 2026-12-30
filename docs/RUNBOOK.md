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

### Check the saved results

Open `data/processed/kaggle_model_metrics.json`. The [benchmark](../scripts/train_kaggle_benchmarks.py)
can print `saved` even when a task failed. Check each entry under `tasks` for an
`error` before comparing scores.

- For `demand_next_day` and `rrp_next_day`, check `test_rows` and compare `best_mae` with `baseline_mae`. Lower is better.
- For `high_price_next_day`, check `test_positive_count` and `test_negative_count` before interpreting `best_f1`.

For example, with 158 consecutive synthetic days at 50 AUD/MWh, both regressions
scored 30 test days each. All prices fell below the 100 AUD/MWh threshold, so
`tasks.high_price_next_day.error` read `High-price target has only one class.`

The [Streamlit dashboard](../app.py) reads `data/processed/data_volume_study_metrics.json`
for **Aggregated Results**. That file belongs to the paused study. If Streamlit
shows `Missing study metrics file`, you can still check the Kaggle report above.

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
