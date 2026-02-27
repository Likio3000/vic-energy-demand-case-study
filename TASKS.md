# Task Tracker

Use this file to keep tabs on completed and upcoming project tasks.

## Completed

| ID | Date | Status | Task | Notes |
|---|---|---|---|---|
| 001 | 2026-02-20 | Done | Project scaffolding created | Created `/data/raw/kaggle`, `/data/raw/aemo`, `/data/processed`, `/docs`, `/notebooks`, `/scripts`. |
| 002 | 2026-02-20 | Done | Data source research and validation | Confirmed Kaggle + AEMO sources and checked update/coverage windows. |
| 003 | 2026-02-20 | Done | Kaggle VIC dataset downloaded | Saved to `/data/raw/kaggle/vic_electricity_daily.csv` via `kagglehub`. |
| 004 | 2026-02-20 | Done | AEMO sample feeds downloaded and inspected | Validated schema for `DispatchIS`, `TradingIS`, `Dispatch (legacy)`, and `HistDemand`. |
| 005 | 2026-02-20 | Done | Python environment created | Created `/.venv` and installed analysis stack (`pandas`, `numpy`, `scikit-learn`, `jupyterlab`, etc.). |
| 006 | 2026-02-20 | Done | Dataset profiling script created | Added `/scripts/profile_energy_data.py` to profile Kaggle + AEMO data quality and coverage. |
| 007 | 2026-02-20 | Done | Inspection summary generated | Produced `/data/processed/inspection_summary.json` with null checks, date ranges, and coverage stats. |
| 008 | 2026-02-20 | Done | Repository hygiene added | Added `/.gitignore` to avoid tracking large local data/artifacts and cache files. |
| 009 | 2026-02-20 | Done | Task tracking file added | Added this `TASKS.md` and backfilled prior completed work. |
| 010 | 2026-02-20 | Done | AEMO ingestion pipeline implemented | Added `/scripts/ingest_aemo_dispatch.py`; parsed nested archives and built clean VIC1 5-minute dataset. |
| 011 | 2026-02-20 | Done | Daily rollups and features implemented | Added `/scripts/build_features.py`; generated AEMO + Kaggle feature tables and summary file. |
| 012 | 2026-02-20 | Done | Baseline model training implemented | Added `/scripts/train_baselines.py`; produced baseline demand/price/spike metrics. |
| 013 | 2026-02-20 | Done | Dashboard implemented | Added `/app.py` (Streamlit) for data + model results visualization. |
| 014 | 2026-02-20 | Done | Pipeline validation completed | Ran ingestion, feature build, training, and syntax checks in `/.venv`. |
| 015 | 2026-02-20 | Done | Runbook documented | Added `/docs/RUNBOOK.md` with step-by-step execution commands. |
| 016 | 2026-02-21 | Done | Expanded AEMO historical window | Re-ingested archives from `2025-02-10` to `2026-02-19` (`107,712` rows; one missing file on `2025-02-09`). |
| 017 | 2026-02-21 | Done | Improved spike baseline setup | Added scaling + class balancing in logistic model; spike recall improved on holdout. |
| 018 | 2026-02-21 | Done | Multi-model comparison training | Upgraded training script to compare multiple models per task and select best model with baseline improvement. |
| 019 | 2026-02-21 | Done | Story-first dashboard redesign | Replaced raw JSON view with narrative sections: context, findings, model comparisons, and method. |
| 020 | 2026-02-21 | Done | Expanded regression model suite | Added Elastic Net + Gradient Boosting models for demand/price and retrained leaderboard metrics. |
| 021 | 2026-02-21 | Done | Dashboard narrative upgrade | Added executive summary, data-source story table, findings charts, and actionable next steps section. |
| 022 | 2026-02-21 | Done | Kaggle-first benchmark pipeline implemented | Added `/scripts/train_kaggle_benchmarks.py` with multi-model comparisons, leakage guard, and holdout metrics JSON output. |
| 023 | 2026-02-21 | Done | Kaggle benchmark section added to dashboard | Added dedicated Streamlit section with Kaggle findings and model leaderboards. |
| 024 | 2026-02-21 | Done | Kaggle feature dictionary documented | Added `/docs/KAGGLE_FEATURE_DICTIONARY.md` covering raw columns, engineered features, and benchmark targets. |
| 029 | 2026-02-21 | Done | Kaggle original naming restored | Updated feature generation + benchmark training to use original Kaggle names (`demand`, `RRP`, `min_temperature`, `max_temperature`) in the processed table. |
| 030 | 2026-02-21 | Done | Time-based validation protocol added | Upgraded Kaggle benchmark training to time-ordered `train/validation/test` (70/15/15), select on validation, and report final metrics on test with split dates in JSON. |
| 031 | 2026-02-21 | Done | Train/test-only benchmark reset + tuned top-5 rerun | Switched Kaggle benchmark back to strict time-ordered `train/test` (80/20) and reran tuned top-5 model suite for demand/price tasks. |
| 032 | 2026-02-21 | Done | AEMO-to-Kaggle schema harmonization script | Added `/scripts/build_aemo_kaggle_compatible.py` to map AEMO 5-minute dispatch into Kaggle-style daily feature names/semantics with weather + calendar enrichment. |
| 033 | 2026-02-21 | Done | Latest-day VIC prediction script | Added `/scripts/predict_latest_vic.py` to train on Kaggle and score next-day demand/price/high-price risk on latest harmonized AEMO row. |
| 034 | 2026-02-21 | Done | Feature meaning crosswalk documented | Added `/docs/AEMO_KAGGLE_SCHEMA_CROSSWALK.md` with exact/derived/proxy mapping and unit/semantic caveats. |
| 035 | 2026-02-21 | Done | Historical AEMO gap ingestion (2020-10-07 to 2025-02-09) | Added `/scripts/ingest_aemo_gap_nemosis.py` and generated `457,055` VIC1 5-minute rows via `nemosis` into `/data/processed/aemo_vic1_dispatch_5min_gap.parquet`. |
| 036 | 2026-02-21 | Done | Gap harmonized to Kaggle-compatible daily features | Generated `/data/processed/features/aemo_kaggle_compatible_gap_20201007_20250209.parquet` (`1,587` daily rows) with weather/calendar enrichment. |
| 037 | 2026-02-21 | Done | Continuous AEMO dataset stitched (2020-10-07 to 2026-02-19) | Combined gap + recent feeds into `/data/processed/aemo_vic1_dispatch_5min_full_20201007_20260219.parquet` and built matching Kaggle-compatible daily table (`1,962` rows). |
| 038 | 2026-02-21 | Done | Data-volume experiment script added | Added `/scripts/train_data_volume_study.py` to compare Kaggle-only vs Kaggle+AEMO tracks on the same recent holdout window. |
| 039 | 2026-02-21 | Done | Data-volume study results generated | Produced `/data/processed/data_volume_study_metrics.json`; full-combined track beat Kaggle-only on demand, price, and high-price F1. |
| 040 | 2026-02-21 | Done | Streamlit study narrative section added | Updated `/app.py` with “Less Data vs More Data” section showing setup, task-level deltas, and track-by-track metrics tables. |
| 041 | 2026-02-21 | Done | Added recent-only comparison track | Extended `/scripts/train_data_volume_study.py` with `recent_only` training window (`--recent-train-days`) for recency-vs-volume testing. |
| 042 | 2026-02-21 | Done | Streamlit upgraded to 3-track study view | Updated `/app.py` data-volume section to support dynamic 2/3-track rendering with pairwise deltas (`full vs kaggle`, `recent vs kaggle`, `full vs recent`). |
| 043 | 2026-02-21 | Done | Streamlit narrative simplified to one case study | Rebuilt `/app.py` around one focus only: next-day demand with three tracks + data integrity review + dataset previews. |
| 044 | 2026-02-23 | Done | Dataframe schema alignment and preview cleanup | Standardized canonical feature names and left-to-right order across all three datasets in `/app.py`, added feature-availability matrix with partial markers, and hid lag/rolling features from preview tables while documenting them in the UI. |
| 045 | 2026-02-26 | Done | Streamlit narrative reframed as professional case study | Rewrote scope and experiment narrative in `/app.py` to explain objective, model choice tradeoffs, and 3-track methodology (Kaggle-only vs full-combined vs recent-only) with a clearer hypothesis-driven flow. |
| 046 | 2026-02-28 | Done | Added visual intro and end-to-end storyline flow | Updated `/app.py` with a colored intro card, explicit study journey, and section sequencing (`1` to `5`) so the Streamlit reads as one continuous argument from hypothesis to evidence and data-quality checks. |
| 047 | 2026-02-28 | Done | Narrative alignment + test prediction explorer | Updated `/app.py` to align numbered storyline with actual sections, explain baseline MAE explicitly, move dataset table preview earlier, remove low-value feature-availability table, and add a new track switcher chart showing test `actual vs predicted` demand for a short window (7/14/30 days). |
| 048 | 2026-02-28 | Done | Monthly navigation in visual test chart | Updated `/app.py` visual test section to remove 7/14-day options and support month-by-month navigation across all holdout months, keeping the plot focused on one month at a time (about 30 days). |
| 049 | 2026-02-28 | Done | Simplified visual test panel (removed MAE text/metrics) | Updated `/app.py` visual test section to remove explanatory monthly caption and MAE cards, leaving only the monthly real-vs-predicted chart plus detail table for a cleaner read. |
| 050 | 2026-02-28 | Done | Added MAE explanation at the start of the case study | Updated `/app.py` intro section to explain what MAE is, why lower is better, and why it is the main metric used to compare dataset quality in this experiment. |
| 051 | 2026-02-28 | Done | Removed test data table and dropped appendix section | Updated `/app.py` point 5 to show only the chart (no data table) and removed the appendix/data-integrity block entirely from the Streamlit flow. |
| 052 | 2026-02-28 | Done | Made point 4 chart-first (MAE + gain visuals) | Updated `/app.py` point 4 to replace track results table with bar charts for `Baseline MAE vs Model MAE` and `% gain vs baseline`, prioritizing visual comparison over tabular metrics. |
| 053 | 2026-02-28 | Done | Reduced point 4 to a single gain chart | Updated `/app.py` point 4 to keep only `Ganancia Del Modelo Frente Al Baseline`, removing the extra MAE comparison chart for a cleaner visual narrative. |
| 054 | 2026-02-28 | Done | Removed remaining point-4 metric cards | Updated `/app.py` point 4 to remove holdout/recent meta cards and pairwise delta metrics (`Full vs Kaggle`, `Recent vs Kaggle`, `Full vs Recent`), leaving only the gain chart + short conclusion. |
| 055 | 2026-02-28 | Done | Added dedicated model-choice panel and removed duplicate text | Updated `/app.py` to add a second colored panel under the case-study map explaining the Gradient Boosting choice (strengths/limits) and removed that repeated model block from section 2 to reduce visual load. |
| 056 | 2026-02-28 | Done | Simplified intro text and softened model-panel color | Updated `/app.py` to remove the intro “Recorrido” and holdout/baseline caption lines, and changed the model-choice panel to a soft pink theme while keeping it directly below the case-study map. |
| 057 | 2026-02-28 | Done | Unified model-panel color with case-study map and trimmed duplicate text | Updated `/app.py` to use the same color palette as the “Mapa Del Case Study” panel for the model card and removed the redundant “Fortalezas” line, keeping only the core rationale + limits. |
| 058 | 2026-02-28 | Done | Increased main dashboard title size | Updated `/app.py` to render the main title with custom HTML styling (`3.4rem`) so “VIC Next-Day Demand Case Study” appears larger and more prominent. |
| 059 | 2026-02-28 | Done | Translated Streamlit UI copy to English | Updated `/app.py` to translate remaining Spanish headers, captions, cards, labels, and helper texts into English for consistent language across the dashboard. |
| 060 | 2026-02-28 | Done | Refined point-4 gain chart styling | Updated `/app.py` point 4 to use a custom Altair bar chart with thinner bars and a y-axis starting at 20% to make gain differences more visually readable. |
| 061 | 2026-02-28 | Done | Replaced point-4 bars with lollipop chart | Updated `/app.py` point 4 to swap the bar plot for a cleaner Altair lollipop chart (stem + point + label) while keeping the 20% floor to improve readability. |
| 062 | 2026-02-28 | Done | Adjusted point-4 chart baseline floor to 30% | Updated `/app.py` lollipop chart settings to start the x-axis at 30% (instead of 20%) for tighter visual focus on higher-gain tracks. |
| 063 | 2026-02-28 | Done | Reworded and centered winner callout in point 4 | Updated `/app.py` to replace “Best holdout MAE” with a centered plain-language banner: “The best dataset is: …” for clearer, less technical storytelling. |
| 064 | 2026-02-28 | Done | Restored green success styling for winner callout | Updated `/app.py` point-4 winner banner to keep the new plain-language text while switching back to a green success theme for visual consistency. |
| 065 | 2026-02-28 | Done | Increased winner-banner green intensity | Updated `/app.py` point-4 winner callout colors to a brighter electric green background/border palette for stronger emphasis. |

## Next

| ID | Date | Status | Task | Notes |
|---|---|---|---|---|
| 025 | 2026-02-21 | Pending | Add Kaggle model report notebook | Create an explainer notebook with Kaggle-only EDA, assumptions, and result interpretation. |
| 026 | 2026-02-21 | Pending | Harden CLI UX | Add `Makefile`/task runner commands for one-command pipeline execution. |
| 027 | 2026-02-21 | Parked | Expand AEMO historical dataset | Parked per scope decision to focus only on Kaggle for now. |
| 028 | 2026-02-21 | Parked | Build combined Kaggle + AEMO training set | Parked until Kaggle-only benchmark track is fully stabilized. |
