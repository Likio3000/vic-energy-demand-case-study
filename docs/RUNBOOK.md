# VIC Energy Demand Case Study Runbook

Current scope: **Kaggle-only**. AEMO steps are retained for reference but parked.

## 1) Activate environment

```bash
source /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/.venv/bin/activate
```

## Kaggle-Only Quick Path (Current Focus)

```bash
python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/build_features.py \
  --kaggle-csv /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/raw/kaggle/vic_electricity_daily.csv \
  --aemo-5min /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/aemo_vic1_dispatch_5min.parquet \
  --out-dir /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features

python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/train_kaggle_benchmarks.py \
  --kaggle-features /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/kaggle_daily_features.parquet \
  --out /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/kaggle_model_metrics.json

streamlit run /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/app.py
```

## 2) Ingest AEMO dispatch archive

```bash
python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/ingest_aemo_dispatch.py \
  --start-date 2025-12-01 \
  --end-date 2026-02-18 \
  --region VIC1 \
  --out /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/aemo_vic1_dispatch_5min.parquet
```

## 3) Build daily features

```bash
python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/build_features.py \
  --kaggle-csv /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/raw/kaggle/vic_electricity_daily.csv \
  --aemo-5min /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/aemo_vic1_dispatch_5min.parquet \
  --out-dir /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features
```

## 4) Train baselines

```bash
python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/train_baselines.py \
  --aemo-features /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/aemo_daily_features.parquet \
  --out /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/model_metrics.json
```

## 4b) Train Kaggle-first benchmark track

```bash
python /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/train_kaggle_benchmarks.py \
  --kaggle-features /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/kaggle_daily_features.parquet \
  --out /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/kaggle_model_metrics.json
```

## 5) Launch dashboard

```bash
streamlit run /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/app.py
```

## Key outputs

- `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/aemo_vic1_dispatch_5min.parquet`
- `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/aemo_daily_features.parquet`
- `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/kaggle_daily_features.parquet`
- `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/model_metrics.json`
- `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/kaggle_model_metrics.json`
