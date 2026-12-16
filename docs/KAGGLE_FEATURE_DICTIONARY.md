# Kaggle Feature Dictionary

Scope note: this project is currently **Kaggle-only**. AEMO work is parked for now.

Dataset:
- Source file: `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/raw/kaggle/vic_electricity_daily.csv`
- Engineered feature file: `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/kaggle_daily_features.parquet`
- Coverage: `2015-01-01` to `2020-10-06`
- Rows: `2,106`

## Raw Columns (Original Kaggle)

| Column | Meaning | Unit / Type | Notes |
|---|---|---|---|
| `date` | Calendar date of the record | date | One row per day. |
| `demand` | Total daily electricity demand | MWh | Kept in original naming. |
| `RRP` | Regional reference price (daily value in this dataset) | AUD/MWh | Kept in original naming. |
| `demand_pos_RRP` | Portion of daily demand transacted at positive prices | MWh | Useful for separating normal vs negative-price behavior. |
| `RRP_positive` | Average positive price weighted by demand | AUD/MWh | Only positive-price intervals contribute. |
| `demand_neg_RRP` | Portion of daily demand transacted at negative prices | MWh | Captures exposure to negative pricing periods. |
| `RRP_negative` | Average negative price weighted by demand | AUD/MWh | Values are `<= 0`. |
| `frac_at_neg_RRP` | Fraction of the day with negative prices | proportion (0-1) | Example: `0.25` means 25% of intervals had negative price. |
| `min_temperature` | Daily minimum temperature | Celsius | Kept in original naming. |
| `max_temperature` | Daily maximum temperature | Celsius | Kept in original naming. |
| `solar_exposure` | Daily solar exposure | MJ/m^2 | 1 missing value in dataset. |
| `rainfall` | Daily rainfall | mm | 3 missing values in dataset. |
| `school_day` | Whether schools were open | `Y`/`N` | Encoded to binary in features table. |
| `holiday` | Whether the date is a public holiday | `Y`/`N` | Encoded to binary in features table. |

## Engineered Feature Columns (Model Table)

The day offsets below assume consecutive dates. Lags count observed rows and rolling windows include the current row and up to six preceding rows. If 29 February 2024 is missing, the one-row lag on 1 March uses 28 February. The next-day target for 28 February stays missing.

The [feature timing test](../tests/test_kaggle_feature_causality.py) changes demand and price on 9 January and checks that earlier features stay the same. Run it from the repository root with `python -m unittest discover -s tests -p test_kaggle_feature_causality.py`.

| Column | Meaning | Formula / Encoding | Notes |
|---|---|---|---|
| `date` | Calendar date | parsed datetime | Index key for time-ordered modeling. |
| `demand` | Daily demand | from raw `demand` | Same unit as raw data. |
| `RRP` | Daily price | from raw `RRP` | Same unit as raw data. |
| `demand_pos_RRP` | Same as raw | passthrough | No transformation. |
| `RRP_positive` | Same as raw | passthrough | No transformation. |
| `demand_neg_RRP` | Same as raw | passthrough | No transformation. |
| `RRP_negative` | Same as raw | passthrough | No transformation. |
| `frac_at_neg_RRP` | Same as raw | passthrough | No transformation. |
| `min_temperature` | Min temperature | passthrough | Celsius. |
| `max_temperature` | Max temperature | passthrough | Celsius. |
| `solar_exposure` | Same as raw | passthrough | MJ/m^2. |
| `rainfall` | Same as raw | passthrough | mm. |
| `school_day` | School-day flag | `1` if raw `Y`, else `0` | Binary feature. |
| `holiday` | Holiday flag | `1` if raw `Y`, else `0` | Binary feature. |
| `day_of_week` | Day index | `date.dayofweek` | `0=Mon ... 6=Sun`. |
| `month` | Month number | `date.month` | `1..12`. |
| `week_of_year` | ISO week number | `date.isocalendar().week` | `1..53`. |
| `is_weekend` | Weekend flag | `1` if `day_of_week` in `{5,6}`, else `0` | Binary calendar feature. |
| `demand_lag_1` | Previous day demand | `demand(t-1)` | 1 leading null by construction. |
| `demand_lag_7` | Demand one week ago | `demand(t-7)` | 7 leading nulls by construction. |
| `demand_roll_mean_7` | 7-day rolling mean demand | mean of `t-6..t` demand | Uses `min_periods=3`; early rows may be null. |
| `demand_roll_std_7` | 7-day rolling std of demand | std of `t-6..t` demand | Uses `min_periods=3`; early rows may be null. |
| `RRP_lag_1` | Previous day price | `RRP(t-1)` | 1 leading null by construction. |
| `RRP_lag_7` | Price one week ago | `RRP(t-7)` | 7 leading nulls by construction. |
| `RRP_roll_mean_7` | 7-day rolling mean price | mean of `t-6..t` RRP | Uses `min_periods=3`. |
| `RRP_roll_std_7` | 7-day rolling std of price | std of `t-6..t` RRP | Uses `min_periods=3`. |

## Benchmark-Only Derived Targets (Created During Training)

These are created inside `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/train_kaggle_benchmarks.py` and are not persisted in the parquet feature table.

| Column | Meaning | Formula |
|---|---|---|
| `next_day_demand` | Next-day demand target | `demand(t+1)` |
| `next_day_RRP` | Next-day price target | `RRP(t+1)` |
| `next_day_high_price` | Next-day high-price event target | `1` if `next_day_RRP >= 100`, else `0` |
| `prev_day_high_price` | Previous-day high-price baseline feature | `1` if `RRP(t-1) >= 100`, else `0` |

## Modeling Guardrail

For next-day forecasting, use features that would be available by end-of-day `t` to predict day `t+1`, and avoid using same-day target values as predictors to prevent leakage.
