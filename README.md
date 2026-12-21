# VIC Energy Demand Case Study

Forecasting-focused case study for Victoria electricity demand and price, built with Python, scikit-learn, and Streamlit.

## Quick start

From a fresh clone, run this command from the repository root with Python 3.9 or newer. It reads the [four synthetic daily readings](examples/synthetic_daily_demand.csv) using the standard library.

```bash
python3 scripts/demo_missing_day.py
```

The [demo script](scripts/demo_missing_day.py) prints this table in your terminal. It writes no files.

```text
Synthetic daily demand (MWh)
date        observed  next day
2025-01-01       100  120
2025-01-02       120  unavailable (missing day)
2025-01-04        95  105
2025-01-05       105  unavailable (end of sample)
```

The next reading after 2 January is 95 MWh on 4 January. Using it as tomorrow's demand would skip the missing day. The demo marks the 2 January target as unavailable.

### Optional check against the Kaggle benchmark

The [regression test](tests/test_regressions.py#L35-L38) runs the same CSV through the [benchmark's `next_day_series` function](scripts/train_kaggle_benchmarks.py#L123-L128) without training a model or downloading data. Only the dashboard needs Streamlit and Altair.

From the repository root, activate a virtual environment and run the commands below. Skip the first line if the three packages are already installed.

```bash
python3 -m pip install numpy pandas scikit-learn
python3 -m unittest discover -s tests -p test_regressions.py -k test_demo_fixture_matches_kaggle_targets -v
```

Look for `Ran 1 test` and `OK`. The test checks that only two dates have next-day targets, **120 MWh for 1 January** and **105 MWh for 4 January**.

## Study scope

The current track uses daily Victoria electricity data from Kaggle to compare next-day demand, price and high-price baselines. The earlier AEMO VIC1 five-minute work, combined-history comparisons and live-style predictions are paused. The [runbook](docs/RUNBOOK.md) separates the Kaggle workflow from those historical steps. The full study and Streamlit dashboard require external inputs.

## Tech Stack

- Python 3.9
- NumPy
- pandas
- scikit-learn
- Streamlit
- Altair

## Repository Layout

```text
.
├── app.py
├── docs/
├── examples/
├── scripts/
└── tests/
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
