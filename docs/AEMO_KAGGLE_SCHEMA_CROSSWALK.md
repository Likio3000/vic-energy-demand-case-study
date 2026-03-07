# AEMO -> Kaggle Feature Crosswalk

Purpose: define a single feature contract so live AEMO data can be transformed into the same naming + meaning style as the Kaggle training table.

## Scope and date windows

- Kaggle table (`kaggle_daily_features.parquet`): `2015-01-01` to `2020-10-06` (daily).
- AEMO 5-minute dispatch table (`aemo_vic1_dispatch_5min.parquet`): currently `2025-02-10` to `2026-02-19`.
- Harmonized AEMO table (`aemo_kaggle_compatible_features.parquet`): same AEMO date window, Kaggle-style columns.

## Compatibility levels

- `Exact`: same concept and unit.
- `Derived-Equivalent`: same intent, computed from lower-granularity AEMO records.
- `Proxy`: close but not guaranteed identical to original Kaggle construction.

## Column mapping

| Kaggle-style column | AEMO source / formula | Compatibility | Notes |
|---|---|---|---|
| `date` | `settlementdate` floored to day | Exact | Daily index key. |
| `demand` | `sum(totaldemand_mw * 5/60)` across day | Derived-Equivalent | Daily energy from 5-minute power snapshots. |
| `RRP` | demand-weighted average of 5-min `rrp` | Derived-Equivalent | Uses interval MWh as weight. |
| `demand_pos_RRP` | `sum(demand_mwh_interval where rrp > 0)` | Derived-Equivalent | Directly from interval-level filtering. |
| `RRP_positive` | demand-weighted `rrp` over intervals with `rrp > 0` | Derived-Equivalent | `NaN` if no positive-price intervals. |
| `demand_neg_RRP` | `sum(demand_mwh_interval where rrp < 0)` | Derived-Equivalent | Captures negative-price demand exposure. |
| `RRP_negative` | demand-weighted `rrp` over intervals with `rrp < 0` | Derived-Equivalent | `NaN` if no negative-price intervals. |
| `frac_at_neg_RRP` | `mean(rrp < 0)` over intervals | Derived-Equivalent | Fraction in [0,1]. |
| `min_temperature` | Open-Meteo `temperature_2m_min` | Proxy | Melbourne-point weather proxy for VIC demand zone. |
| `max_temperature` | Open-Meteo `temperature_2m_max` | Proxy | Same station/proxy caveat. |
| `rainfall` | Open-Meteo `rain_sum` | Proxy | Daily precipitation sum. |
| `solar_exposure` | Open-Meteo `shortwave_radiation_sum` | Proxy | Same unit family as Kaggle (`MJ/m^2`). |
| `holiday` | Victorian public holidays iCal, date in holiday set -> `1` else `0` | Derived-Equivalent | Public-holiday logic is explicit/reproducible. |
| `school_day` | weekday AND in-school-term AND not public holiday | Proxy | Uses Vic school terms iCal and weekday rule. |
| `day_of_week` | `date.dayofweek` | Exact | `0=Mon ... 6=Sun`. |
| `month` | `date.month` | Exact | `1..12`. |
| `week_of_year` | ISO week number | Exact | `1..53`. |
| `is_weekend` | `day_of_week in {5,6}` | Exact | Binary. |
| `demand_lag_1`, `demand_lag_7` | shifted `demand` | Exact | Same feature engineering pattern. |
| `demand_roll_mean_7`, `demand_roll_std_7` | rolling stats on `demand` | Exact | `window=7`, `min_periods=3`. |
| `RRP_lag_1`, `RRP_lag_7` | shifted `RRP` | Exact | Same pattern as Kaggle table. |
| `RRP_roll_mean_7`, `RRP_roll_std_7` | rolling stats on `RRP` | Exact | Same pattern as Kaggle table. |

## Important semantic caveats

1. `demand` alignment:
   - Kaggle `demand` is already daily.
   - AEMO is 5-minute dispatch; daily demand is reconstructed from interval-level `totaldemand_mw`.
2. `RRP` alignment:
   - Kaggle provides daily `RRP`.
   - AEMO reconstruction uses demand-weighted daily average to better align with demand-sensitive economics.
3. Weather representativeness:
   - Kaggle weather columns may come from a different station/processing pipeline.
   - AEMO harmonization uses Melbourne-point Open-Meteo daily weather as a consistent proxy.
4. Calendar logic:
   - `holiday` is explicit public holiday.
   - `school_day` is a rule-based proxy from term dates + weekday + non-holiday.

## Implemented scripts

- Harmonization build:
  - `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/build_aemo_kaggle_compatible.py`
- Latest-day prediction using harmonized live row:
  - `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/scripts/predict_latest_vic.py`

## Current output artifacts

- Harmonized features:
  - `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/aemo_kaggle_compatible_features.parquet`
- Harmonization summary:
  - `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/features/aemo_kaggle_compatible_summary.json`
- Latest prediction payload:
  - `/Users/alexbethune/Projects/Data_analyst/vic-energy-demand-case-study/data/processed/latest_vic_predictions.json`
