#!/usr/bin/env python3
"""Focused Streamlit app for the VIC next-day demand data-volume case study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor


ROOT = Path(__file__).parent
FEATURES_DIR = ROOT / "data" / "processed" / "features"
KAGGLE_FEATURES_PATH = FEATURES_DIR / "kaggle_daily_features.parquet"
AEMO_FEATURES_CANDIDATES = [
    FEATURES_DIR / "aemo_kaggle_compatible_full_20201007_20260219.parquet",
    FEATURES_DIR / "aemo_kaggle_compatible_features.parquet",
    FEATURES_DIR / "aemo_daily_features.parquet",
]
VOLUME_STUDY_PATH = ROOT / "data" / "processed" / "data_volume_study_metrics.json"


CANONICAL_RENAME_MAP = {
    "demand_mwh": "demand",
    "weighted_rrp": "RRP",
    "mean_rrp": "RRP",
    "neg_price_share": "frac_at_neg_RRP",
}

DISPLAY_COLUMN_ORDER = [
    "date",
    "demand",
    "RRP",
    "demand_pos_RRP",
    "RRP_positive",
    "demand_neg_RRP",
    "RRP_negative",
    "frac_at_neg_RRP",
    "min_temperature",
    "max_temperature",
    "solar_exposure",
    "rainfall",
    "school_day",
    "holiday",
    "day_of_week",
    "month",
    "week_of_year",
    "is_weekend",
]

HIDDEN_FEATURE_PATTERNS = ("_lag_", "_roll_")

DEMAND_FEATURES = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_roll_mean_7",
    "RRP_lag_1",
    "frac_at_neg_RRP",
    "min_temperature",
    "max_temperature",
    "solar_exposure",
    "rainfall",
    "day_of_week",
    "month",
    "is_weekend",
    "school_day",
    "holiday",
]

LAG_WARMUP_COLS = [
    "demand_lag_1",
    "demand_lag_7",
    "demand_roll_mean_7",
    "RRP_lag_1",
    "RRP_lag_7",
    "RRP_roll_mean_7",
]


def is_hidden_feature(column_name: str) -> bool:
    return any(pattern in column_name for pattern in HIDDEN_FEATURE_PATTERNS)


def canonicalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    out = df.copy()
    for source_name, canonical_name in CANONICAL_RENAME_MAP.items():
        if source_name not in out.columns:
            continue
        if canonical_name in out.columns:
            out[canonical_name] = out[canonical_name].combine_first(out[source_name])
            out = out.drop(columns=[source_name])
        else:
            out = out.rename(columns={source_name: canonical_name})

    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
        out = out.sort_values("date").reset_index(drop=True)
    return out


def prepare_display_frames(
    frames: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame, dict[str, list[str]], list[str]]:
    clean_frames: dict[str, pd.DataFrame] = {}
    hidden_features_by_dataset: dict[str, list[str]] = {}
    all_visible_columns: set[str] = set()

    for name, df in frames.items():
        if df.empty:
            clean_frames[name] = pd.DataFrame()
            hidden_features_by_dataset[name] = []
            continue

        canonical = canonicalize_frame(df)
        hidden_cols = sorted([col for col in canonical.columns if is_hidden_feature(col)])
        visible = canonical.drop(columns=hidden_cols, errors="ignore")

        clean_frames[name] = visible
        hidden_features_by_dataset[name] = hidden_cols
        all_visible_columns.update(visible.columns.tolist())

    ordered_columns = DISPLAY_COLUMN_ORDER + sorted(
        [col for col in all_visible_columns if col not in DISPLAY_COLUMN_ORDER]
    )
    ordered_columns = list(dict.fromkeys(ordered_columns))

    active_datasets = [name for name, df in clean_frames.items() if not df.empty]
    if not active_datasets:
        active_datasets = list(frames.keys())

    availability_rows: list[dict[str, Any]] = []
    partial_features: list[str] = []
    for feature in ordered_columns:
        present_count = 0
        row: dict[str, Any] = {"Feature": feature}
        for dataset_name, dataset_df in clean_frames.items():
            has_feature = not dataset_df.empty and feature in dataset_df.columns
            row[dataset_name] = "Yes" if has_feature else "No"
            if dataset_name in active_datasets and has_feature:
                present_count += 1

        row["Status"] = "Shared" if present_count == len(active_datasets) else "Partial"
        if row["Status"] == "Partial":
            partial_features.append(feature)
        availability_rows.append(row)

    availability_df = pd.DataFrame(availability_rows)
    if not availability_df.empty:
        availability_df = availability_df[
            ["Feature", "Status"] + [name for name in frames.keys()]
        ].reset_index(drop=True)

    display_name_map = {
        feature: (f"{feature} *" if feature in partial_features else feature) for feature in ordered_columns
    }
    aligned_frames: dict[str, pd.DataFrame] = {}
    for name, df in clean_frames.items():
        if df.empty:
            aligned_frames[name] = pd.DataFrame(columns=[display_name_map[c] for c in ordered_columns])
            continue

        out = df.copy()
        for feature in ordered_columns:
            if feature not in out.columns:
                out[feature] = pd.NA
        out = out[ordered_columns].rename(columns=display_name_map)
        aligned_frames[name] = out

    return clean_frames, aligned_frames, availability_df, hidden_features_by_dataset, partial_features


def resolve_display_column(df: pd.DataFrame, feature_name: str) -> str | None:
    if feature_name in df.columns:
        return feature_name
    starred = f"{feature_name} *"
    if starred in df.columns:
        return starred
    return None


def load_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
    return frame


def load_first_existing_parquet(paths: list[Path]) -> tuple[pd.DataFrame, Path | None]:
    for path in paths:
        if path.exists():
            return load_parquet(path), path
    return pd.DataFrame(), None


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def maybe_int(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{int(value):,}"


def maybe_float(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def pct(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.2f}%"


def filter_complete_days(df: pd.DataFrame, intervals_col: str = "intervals") -> pd.DataFrame:
    out = df.copy()
    if intervals_col in out.columns:
        out = out[out[intervals_col] == 288].copy()
    return out


def next_day_series(df: pd.DataFrame, value_col: str, date_col: str = "date") -> pd.Series:
    current_dates = pd.to_datetime(df[date_col])
    next_dates = current_dates.shift(-1)
    next_values = df[value_col].shift(-1)
    consecutive_mask = next_dates.eq(current_dates + pd.Timedelta(days=1))
    return next_values.where(consecutive_mask)


def build_full_combined(kaggle: pd.DataFrame, aemo: pd.DataFrame) -> pd.DataFrame:
    if kaggle.empty or aemo.empty:
        return pd.DataFrame()

    k = kaggle.copy()
    a = filter_complete_days(aemo)
    k["source"] = "kaggle"
    a["source"] = "aemo_harmonized"

    shared_cols = sorted(set(k.columns).intersection(a.columns))
    if "date" not in shared_cols:
        return pd.DataFrame()

    combined = pd.concat([k[shared_cols], a[shared_cols]], ignore_index=True)
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return combined.reset_index(drop=True)


def build_recent_only(full: pd.DataFrame, study: dict[str, Any]) -> pd.DataFrame:
    if full.empty:
        return pd.DataFrame()
    if not {"recent_window_start", "recent_window_end"}.issubset(study.keys()):
        return pd.DataFrame()

    start = pd.to_datetime(study["recent_window_start"])
    end = pd.to_datetime(study["recent_window_end"])
    out = full[(full["date"] >= start) & (full["date"] <= end)].copy()
    if "source" in out.columns:
        out = out[out["source"] == "aemo_harmonized"].copy()
    return out.reset_index(drop=True)


def drop_lag_warmup_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    needed = [c for c in LAG_WARMUP_COLS if c in df.columns]
    if not needed:
        return df
    return df.dropna(subset=needed).copy()


def build_study_frame_for_predictions(kaggle: pd.DataFrame, aemo: pd.DataFrame) -> pd.DataFrame:
    if kaggle.empty or aemo.empty:
        return pd.DataFrame()

    k = canonicalize_frame(kaggle).copy()
    a = filter_complete_days(canonicalize_frame(aemo)).copy()
    k["source"] = "kaggle"
    a["source"] = "aemo_harmonized"

    shared_cols = sorted(set(k.columns).intersection(a.columns).difference({"source"}))
    cols = ["source", *shared_cols]
    full = pd.concat([k[cols], a[cols]], ignore_index=True).sort_values("date")
    full = full.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    full = drop_lag_warmup_rows(full)

    if "demand" not in full.columns:
        return pd.DataFrame()

    full["next_day_demand"] = next_day_series(full, "demand", "date")
    return full


def fit_predict_track(
    full: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    track_name: str,
) -> pd.DataFrame:
    feature_cols = [c for c in DEMAND_FEATURES if c in full.columns]
    if len(feature_cols) < len(DEMAND_FEATURES):
        return pd.DataFrame()

    required = [*feature_cols, "next_day_demand"]
    frame = full.dropna(subset=required).sort_values("date").copy()
    if frame.empty:
        return pd.DataFrame()

    train = frame[train_mask.loc[frame.index]]
    test = frame[test_mask.loc[frame.index]]
    if train.empty or test.empty:
        return pd.DataFrame()

    model = GradientBoostingRegressor(
        n_estimators=700,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.8,
        random_state=42,
    )
    model.fit(train[feature_cols], train["next_day_demand"])
    pred = model.predict(test[feature_cols])

    out = test[["date", "next_day_demand"]].copy()
    out["predicted_demand"] = pred
    out["track"] = track_name
    out["abs_error"] = (out["next_day_demand"] - out["predicted_demand"]).abs()
    out = out.rename(columns={"next_day_demand": "actual_demand"})
    return out.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def build_demand_predictions_by_track(
    kaggle: pd.DataFrame,
    aemo: pd.DataFrame,
    test_window_start: str | None,
    recent_train_days: int | None,
) -> dict[str, pd.DataFrame]:
    full = build_study_frame_for_predictions(kaggle, aemo)
    if full.empty or "date" not in full.columns:
        return {}

    if test_window_start:
        test_start = pd.to_datetime(test_window_start)
    else:
        unique_dates = sorted(pd.to_datetime(full["date"]).dt.normalize().unique())
        if len(unique_dates) < 365:
            return {}
        test_start = pd.Timestamp(unique_dates[-365])

    recent_days = int(recent_train_days or 730)
    recent_start = test_start - pd.Timedelta(days=recent_days)

    train_mask_all = full["date"] < test_start
    train_mask_kaggle = train_mask_all & (full["source"] == "kaggle")
    train_mask_recent = train_mask_all & (full["source"] == "aemo_harmonized") & (full["date"] >= recent_start)
    test_mask = full["date"] >= test_start

    return {
        "kaggle_only": fit_predict_track(full, train_mask_kaggle, test_mask, "kaggle_only"),
        "full_combined": fit_predict_track(full, train_mask_all, test_mask, "full_combined"),
        "recent_only": fit_predict_track(full, train_mask_recent, test_mask, "recent_only"),
    }


def render_story_intro(study_metrics: dict[str, Any]) -> None:
    st.markdown(
        """
        <div style="
            background: linear-gradient(90deg, #eff9ff 0%, #f4fbf2 100%);
            border: 1px solid #d7e8d5;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
        ">
            <h3 style="margin:0 0 6px 0; color:#134e4a;">Case Study Map</h3>
            <p style="margin:0; color:#1f2937;">
                We start from one question: <b>what improves next-day VIC demand prediction more</b>,
                more historical data or more recent data?
                To answer it, we keep the model family fixed and only change the dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "**MAE (Mean Absolute Error)** measures the average absolute error between actual demand and predicted demand "
        "(in MWh). Lower `MAE` = better. In this study, MAE is our main metric to compare datasets because it is easy "
        "to interpret and penalizes both large and small errors consistently without sign cancellation."
    )


def render_model_choice_panel() -> None:
    st.markdown(
        """
        <div style="
            background: linear-gradient(90deg, #eff9ff 0%, #f4fbf2 100%);
            border: 1px solid #d7e8d5;
            border-radius: 12px;
            padding: 16px 18px;
            margin-top: 8px;
            margin-bottom: 10px;
        ">
            <h3 style="margin:0 0 6px 0; color:#134e4a;">Model Decision: Gradient Boosting Regressor</h3>
            <p style="margin:0 0 8px 0; color:#1f2937;">
                We chose <b>Gradient Boosting Regressor</b> because it usually performs well on tabular data with non-linear
                relationships, feature interactions, and calendar/weather signals.
            </p>
            <p style="margin:0; color:#1f2937;"><b>Limits:</b> less interpretable than linear models and sensitive when strong drift appears outside the historical range.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_study_results(study_metrics: dict[str, Any]) -> None:
    st.header("4) Aggregated Results")
    if not study_metrics:
        st.info("Missing study metrics file. Run `scripts/train_data_volume_study.py` first.")
        return

    study = study_metrics.get("study", {})
    tracks = study_metrics.get("tracks", {})
    comparison = study_metrics.get("comparison", {})

    st.markdown(
        "With the same objective and the same model family, we measure each track to answer the hypothesis."
    )

    label_map = {
        "kaggle_only": "Kaggle-only",
        "full_combined": "Full-combined",
        "recent_only": "Recent-only",
    }

    chart_rows: list[dict[str, Any]] = []
    for track_name in ["kaggle_only", "full_combined", "recent_only"]:
        track = tracks.get(track_name, {})
        task = track.get("tasks", {}).get("demand_next_day", {})
        if not task or "error" in task:
            continue

        chart_rows.append(
            {
                "Track": label_map[track_name],
                "Baseline MAE": float(task.get("baseline_mae")) if task.get("baseline_mae") is not None else None,
                "Model MAE": float(task.get("model_mae")) if task.get("model_mae") is not None else None,
                "Gain vs Baseline (%)": (
                    float(task.get("model_vs_baseline_mae_improvement_pct"))
                    if task.get("model_vs_baseline_mae_improvement_pct") is not None
                    else None
                ),
            }
        )

    if not chart_rows:
        st.info("Not enough data to plot aggregated results.")
        return

    results_df = pd.DataFrame(chart_rows).dropna(subset=["Model MAE"]).sort_values("Model MAE")
    if results_df.empty:
        st.info("Not enough data to plot aggregated results.")
        return

    st.subheader("Model Gain vs Baseline")
    gain_df = results_df[["Track", "Gain vs Baseline (%)"]].dropna().copy()
    if gain_df.empty:
        st.info("Not enough data to plot gain chart.")
    else:
        y_min = 30.0
        y_max = max(y_min + 1.0, float(gain_df["Gain vs Baseline (%)"].max()) + 2.0)
        gain_df = gain_df.sort_values("Gain vs Baseline (%)", ascending=False).copy()
        gain_df["baseline_floor"] = y_min

        stems = (
            alt.Chart(gain_df)
            .mark_rule(color="#60a5fa", strokeWidth=3)
            .encode(
                x=alt.X("Gain vs Baseline (%):Q", scale=alt.Scale(domain=[y_min, y_max]), axis=alt.Axis(title="Gain vs Baseline (%)", format=".1f")),
                x2="baseline_floor:Q",
                y=alt.Y("Track:N", sort="-x", axis=alt.Axis(title=None)),
                tooltip=[
                    alt.Tooltip("Track:N", title="Track"),
                    alt.Tooltip("Gain vs Baseline (%):Q", title="Gain (%)", format=".2f"),
                ],
            )
        )

        points = (
            alt.Chart(gain_df)
            .mark_circle(size=220, color="#1d4ed8")
            .encode(
                x=alt.X("Gain vs Baseline (%):Q", scale=alt.Scale(domain=[y_min, y_max])),
                y=alt.Y("Track:N", sort="-x", axis=alt.Axis(title=None)),
                tooltip=[
                    alt.Tooltip("Track:N", title="Track"),
                    alt.Tooltip("Gain vs Baseline (%):Q", title="Gain (%)", format=".2f"),
                ],
            )
        )

        labels = (
            alt.Chart(gain_df)
            .mark_text(align="left", dx=8, color="#1e293b", fontWeight="bold")
            .encode(
                x=alt.X("Gain vs Baseline (%):Q", scale=alt.Scale(domain=[y_min, y_max])),
                y=alt.Y("Track:N", sort="-x"),
                text=alt.Text("Gain vs Baseline (%):Q", format=".1f"),
            )
        )

        baseline_line = alt.Chart(pd.DataFrame({"x": [y_min]})).mark_rule(color="#94a3b8", strokeDash=[4, 4]).encode(x="x:Q")

        gain_chart = (stems + points + labels + baseline_line).properties(height=220)
        st.altair_chart(gain_chart, use_container_width=True)
        st.caption("Lollipop view with a 30% baseline floor to emphasize relative differences between tracks.")

    demand_comp = comparison.get("demand_next_day", {})

    by_track = demand_comp.get("by_track", {})
    if by_track:
        ranking = sorted(by_track.items(), key=lambda item: item[1])
        winner = ranking[0][0]
        st.markdown(
            f"""
            <div style="text-align:center; padding:8px 10px; margin:6px 0 10px 0; border-radius:8px; background:#bbf7d0; border:1px solid #22c55e;">
                <span style="font-weight:600; color:#1f2937;">The best dataset is:</span>
                <span style="font-weight:800; color:#14532d;"> {label_map.get(winner, winner)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if len(ranking) > 1:
            second = ranking[1][0]
            st.markdown(
                f"Quick read: **{label_map.get(winner, winner)}** outperforms **{label_map.get(second, second)}** "
                "on the same test window, reinforcing the study conclusion."
            )


def render_data_snapshot(
    aligned_frames: dict[str, pd.DataFrame],
    hidden_features_by_dataset: dict[str, list[str]],
) -> None:
    st.header("3) Data Snapshot")
    st.caption(
        "Columns are aligned left-to-right across the three datasets. Columns marked with `*` are dataset-specific. "
        "Lag/rolling features are hidden for readability."
    )
    tabs = st.tabs(list(aligned_frames.keys()))

    for tab, (name, df) in zip(tabs, aligned_frames.items()):
        with tab:
            if df.empty:
                st.info("Dataset unavailable.")
                continue

            st.dataframe(df.head(25), use_container_width=True, hide_index=True)
            hidden_count = len(hidden_features_by_dataset.get(name, []))
            st.caption(f"First 25 rows of {name}. Hidden lag/rolling columns: {hidden_count}.")


def render_prediction_explorer(predictions_by_track: dict[str, pd.DataFrame]) -> None:
    st.header("5) Visual Test: Actual vs Predicted Demand")
    if not predictions_by_track:
        st.info("No predictions available to display.")
        return

    label_to_track = {
        "Kaggle-only": "kaggle_only",
        "Full-combined": "full_combined",
        "Recent-only": "recent_only",
    }
    available_labels = [
        label for label, key in label_to_track.items() if key in predictions_by_track and not predictions_by_track[key].empty
    ]
    if not available_labels:
        st.info("No predictions available for the current tracks.")
        return

    c1, c2 = st.columns([2, 2])
    with c1:
        selected_label = st.selectbox("Select model/track", available_labels, index=0)

    track_key = label_to_track[selected_label]
    pred_df = predictions_by_track[track_key].copy().sort_values("date")
    if pred_df.empty:
        st.info("This track has no available predictions.")
        return

    pred_df["year_month"] = pred_df["date"].dt.to_period("M")
    months = sorted(pred_df["year_month"].dropna().unique(), reverse=True)
    month_labels = [str(m) for m in months]
    with c2:
        selected_month_label = st.selectbox(
            "Select test month",
            month_labels,
            index=0,
            help="Each view shows one holdout month to compare actual vs predicted.",
        )

    selected_month = pd.Period(selected_month_label, freq="M")
    pred_window = pred_df[pred_df["year_month"] == selected_month].copy()
    if pred_window.empty:
        st.info("No rows available for the selected month.")
        return

    chart_data = pred_window[["date", "actual_demand", "predicted_demand"]].set_index("date")
    chart_data = chart_data.rename(columns={"actual_demand": "Actual", "predicted_demand": "Predicted"})
    st.line_chart(chart_data, height=320)


def main() -> None:
    st.set_page_config(page_title="VIC Demand Study", layout="wide")
    st.markdown(
        "<h1 style='font-size: 3.4rem; margin-bottom: 0.2rem;'>VIC Next-Day Demand Case Study</h1>",
        unsafe_allow_html=True,
    )
    st.caption("Case study: daily demand prediction in VIC focused on data volume vs data recency.")

    kaggle = load_parquet(KAGGLE_FEATURES_PATH)
    aemo, _ = load_first_existing_parquet(AEMO_FEATURES_CANDIDATES)
    study_metrics = load_json(VOLUME_STUDY_PATH)

    full_combined = build_full_combined(kaggle, aemo)
    recent_only = build_recent_only(full_combined, study_metrics.get("study", {}))
    raw_frames = {
        "Kaggle-only": kaggle,
        "Full-combined": full_combined,
        "Recent-only": recent_only,
    }
    _, aligned_frames, _, hidden_features_by_dataset, _ = (
        prepare_display_frames(raw_frames)
    )
    study = study_metrics.get("study", {})
    predictions_by_track = build_demand_predictions_by_track(
        kaggle,
        aemo,
        study.get("test_window_start"),
        study.get("recent_train_days"),
    )

    render_story_intro(study_metrics)
    render_model_choice_panel()
    st.divider()

    st.header("1) Question and Hypothesis")
    st.markdown(
        "In this case study, we focus on **predicting next-day electricity demand (VIC)**. "
        "Working hypothesis: more history may improve generalization, but recency may better capture the current regime."
    )
    st.header("2) Experimental Design and Baseline")
    st.subheader("Experiment Tracks")
    st.markdown(
        "1. **Kaggle-only**: train only on the original challenge dataset (reference baseline).\n"
        "2. **Full-combined**: Kaggle + harmonized dataset we built via APIs (AEMO + enrichments), to test the impact of more history.\n"
        "3. **Recent-only**: only a recent window from the harmonized dataset, to test whether recency beats volume."
    )
    st.markdown(
        "We keep the same objective and the same model family across all tracks so the comparison stays fair and actionable."
    )
    st.markdown(
        "**Baseline MAE**: we compare against a naive forecast (`demand_lag_1`), meaning we use yesterday's demand as tomorrow's prediction."
    )

    st.divider()
    render_data_snapshot(aligned_frames, hidden_features_by_dataset)

    st.divider()
    render_study_results(study_metrics)
    st.divider()
    render_prediction_explorer(predictions_by_track)


if __name__ == "__main__":
    main()
