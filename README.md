# VIC Energy Demand Case Study

Forecasting-focused case study for Victoria electricity demand and price, built with Python, scikit-learn, and Streamlit.

## What This Project Covers

- Builds daily forecasting features from:
  - the Kaggle Victoria electricity demand dataset
  - AEMO VIC1 5-minute dispatch data
- Trains benchmark models for:
  - next-day demand
  - next-day price
  - next-day high-price / spike classification
- Compares data-volume strategies:
  - Kaggle-only
  - full combined history
  - recent-only training
- Serves a Streamlit dashboard for exploring the case study results

## Tech Stack

- Python 3.9
- pandas
- scikit-learn
- Streamlit
- Altair

## Repository Layout

```text
.
├── app.py
├── docs/
├── scripts/
├── tests/
├── data/
│   ├── raw/         # ignored from git
│   └── processed/   # ignored from git
└── notebooks/
```

## Quick Start

1. Create or activate the virtual environment:

```bash
cd /Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study
source .venv/bin/activate
```

2. Build features:

```bash
python scripts/build_features.py \
  --kaggle-csv data/raw/kaggle/vic_electricity_daily.csv \
  --aemo-5min data/processed/aemo_vic1_dispatch_5min.parquet \
  --out-dir data/processed/features
```

3. Train benchmark reports:

```bash
python scripts/train_kaggle_benchmarks.py \
  --kaggle-features data/processed/features/kaggle_daily_features.parquet \
  --out data/processed/kaggle_model_metrics.json

python scripts/train_baselines.py \
  --aemo-features data/processed/features/aemo_daily_features.parquet \
  --out data/processed/model_metrics.json

python scripts/train_data_volume_study.py \
  --kaggle-features data/processed/features/kaggle_daily_features.parquet \
  --aemo-compatible-features data/processed/features/aemo_kaggle_compatible_full_20201007_20260219.parquet \
  --out data/processed/data_volume_study_metrics.json
```

4. Run the dashboard:

```bash
streamlit run app.py
```

## Prediction Script

To generate the latest next-day forecast from the harmonized live-style feature table:

```bash
python scripts/predict_latest_vic.py \
  --kaggle-features data/processed/features/kaggle_daily_features.parquet \
  --live-features data/processed/features/aemo_kaggle_compatible_features.parquet \
  --out data/processed/latest_vic_predictions.json
```

## Data Notes

- Raw and processed datasets are intentionally excluded from Git.
- The public repo contains code, docs, and tests only.
- Current pipeline logic avoids using partial AEMO days for live predictions.
- Next-day targets are only created when the next calendar day truly exists, to avoid gap-based label corruption.

## Docs

- [Runbook](docs/RUNBOOK.md)
- [Kaggle Feature Dictionary](docs/KAGGLE_FEATURE_DICTIONARY.md)
- [AEMO to Kaggle Crosswalk](docs/AEMO_KAGGLE_SCHEMA_CROSSWALK.md)

## Tests

```bash
python -m unittest discover -s tests
```

## Public Repository

GitHub: <https://github.com/Likio3000/vic-energy-demand-case-study>
