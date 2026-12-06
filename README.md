# VIC Energy Demand Case Study

Forecasting-focused case study for Victoria electricity demand and price, built with Python, scikit-learn, and Streamlit.

## Quick start

From a fresh clone, run this command from the repository root with Python 3.9 or newer. It reads the [four synthetic daily readings](examples/synthetic_daily_demand.csv) using the standard library.

```bash
python3 scripts/demo_missing_day.py
```

```text
Synthetic daily demand (MWh)
date        observed  next day
2025-01-01       100  120
2025-01-02       120  unavailable (missing day)
2025-01-04        95  105
2025-01-05       105  unavailable (end of sample)
```

The 2 January reading has no next-day target because 3 January is missing. The 4 January reading still has a valid target. The [Kaggle benchmark](scripts/train_kaggle_benchmarks.py) applies this calendar-day rule before model evaluation. The demo illustrates target construction and does not train a forecast.

## Study scope

The current track uses daily Victoria electricity data from Kaggle to compare next-day demand, price and high-price baselines. The earlier AEMO VIC1 five-minute work, combined-history comparisons and live-style predictions are paused. The [runbook](docs/RUNBOOK.md) separates the Kaggle workflow from those historical steps. The full study and Streamlit dashboard require external inputs.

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

## Data Notes

- Raw and processed datasets are intentionally excluded from Git.
- The public repo includes code, docs, tests and the synthetic quick-start fixture.
- Current pipeline logic avoids using partial AEMO days for live predictions.
- Next-day targets are only created when the next calendar day truly exists, to avoid gap-based label corruption.

## Docs

- [Runbook](docs/RUNBOOK.md)
- [Kaggle Feature Dictionary](docs/KAGGLE_FEATURE_DICTIONARY.md)
- [AEMO to Kaggle Crosswalk](docs/AEMO_KAGGLE_SCHEMA_CROSSWALK.md)

## Tests

Check the quick-start output with the standard library:

```bash
python3 -m unittest discover -s tests -p test_demo_missing_day.py
```

With the full study dependencies installed:

```bash
python -m unittest discover -s tests
```

## Public Repository

GitHub: <https://github.com/Likio3000/vic-energy-demand-case-study>
