"""Analytics page - charts from real stored SQLite data and evaluation files only."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.config import DATA_DIR, MODELS_DIR, display_path, get_settings, sanitize_error
from backend.database import get_stats, list_detections
from frontend.components.ui import (
    apply_plotly_theme,
    badge,
    empty_state,
    error_state,
    kv_block,
    loader,
    metric_tile,
    render_card,
    section_title,
)


def _load_metrics_file() -> tuple[dict | None, str | None]:
    """Load real evaluation metrics if present. Returns (dict|None, error|None)."""
    settings = get_settings()
    candidates = [
        settings.model_path.parent / "metrics.json",
        MODELS_DIR / "metrics.json",
        DATA_DIR / "metrics.json",
    ]
    seen: set[str] = set()
    for path in candidates:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    return None, f"Evaluation file '{display_path(path)}' must contain a JSON object."
                return data, None
            except Exception as exc:  # noqa: BLE001
                return None, f"Could not parse '{display_path(path)}' ({sanitize_error(exc)})."
    return None, None


def render() -> None:
    section_title("Analytics", "All charts use real stored detection records and real evaluation files only. No fake numbers.")

    stats: dict = {"total": 0, "real": 0, "fake": 0, "unavailable": 0}
    records: list[dict] = []
    db_err: str | None = None

    try:
        with loader("Loading analytics data..."):
            stats = get_stats()
            records = list_detections(limit=500)
    except Exception as exc:  # noqa: BLE001
        db_err = f"Could not load analytics from SQLite ({sanitize_error(exc)})."

    if db_err:
        error_state("Database error", db_err)
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_tile("Total Analyses", str(stats["total"]))
        with c2:
            metric_tile("Real", str(stats["real"]))
        with c3:
            metric_tile("Fake", str(stats["fake"]))
        with c4:
            metric_tile("Unavailable", str(stats["unavailable"]))

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)

        if not records:
            empty_state(
                "No data to analyze yet",
                "Analytics charts will appear once detection records exist in SQLite.",
            )
        else:
            df = pd.DataFrame(records)
            if "created_at" in df.columns:
                df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601", errors="coerce", utc=True)
                df["date"] = df["created_at"].dt.date

            left, right = st.columns(2, gap="large")

            with left:
                section_title("Result Distribution", "Count of Real / Fake / Unavailable labels.")
                label_counts = df["label"].value_counts().reset_index()
                label_counts.columns = ["label", "count"]
                color_map = {"Real": "#31A24C", "Fake": "#E53935", "Unavailable": "#8A96AD"}
                fig = px.pie(
                    label_counts,
                    names="label",
                    values="count",
                    color="label",
                    color_discrete_map=color_map,
                    hole=0.55,
                )
                fig.update_traces(textposition="inside", textinfo="percent+label")
                apply_plotly_theme(fig)
                st.plotly_chart(fig, width="stretch")

            with right:
                section_title("Media Type Breakdown", "Image vs video analyses.")
                type_counts = df["media_type"].fillna("unknown").str.upper().value_counts().reset_index()
                type_counts.columns = ["media_type", "count"]
                fig2 = px.bar(
                    type_counts,
                    x="media_type",
                    y="count",
                    color="media_type",
                    color_discrete_sequence=["#1877F2", "#4C8DFF", "#8A8D91"],
                )
                apply_plotly_theme(fig2)
                fig2.update_layout(showlegend=False)
                st.plotly_chart(fig2, width="stretch")

            st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)

            section_title("Analyses Over Time", "Number of detections per day (based on stored timestamps).")
            if "date" in df.columns and df["date"].notna().any():
                by_day = df.dropna(subset=["date"]).groupby("date").size().reset_index(name="count")
                by_day["date"] = by_day["date"].astype(str)
                fig3 = px.line(by_day, x="date", y="count", markers=True)
                fig3.update_traces(line_color="#1877F2", marker_color="#1877F2")
                apply_plotly_theme(fig3)
                st.plotly_chart(fig3, width="stretch")
            else:
                st.caption("No valid timestamps available for time-series chart.")

            conf_df = df[df["confidence"].notna()].copy() if "confidence" in df.columns else pd.DataFrame()
            if not conf_df.empty:
                section_title("Confidence Distribution", "Only includes records with a real confidence score.")
                fig4 = px.histogram(conf_df, x="confidence", nbins=20, color_discrete_sequence=["#1877F2"])
                fig4.update_layout(xaxis_title="Confidence (%)", yaxis_title="Count")
                apply_plotly_theme(fig4)
                st.plotly_chart(fig4, width="stretch")

    # Model evaluation metrics - only from real file
    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    section_title("Model Evaluation Metrics", "Shown only when a real metrics.json evaluation file is present.")

    metrics, metrics_err = _load_metrics_file()
    if metrics_err:
        error_state("Evaluation file error", metrics_err)
    elif not metrics:
        render_card(
            body_html=(
                '<div class="kv-row"><span class="kv-key">Evaluation metrics</span>'
                f'<span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
            ),
            compact=True,
        )
        kv_block(
            [
                ("Accuracy", "Unavailable"),
                ("Precision", "Unavailable"),
                ("Recall", "Unavailable"),
                ("F1 Score", "Unavailable"),
                ("AUC", "Unavailable"),
            ]
        )
        st.info(
            "No evaluation metrics file found. Place a real `metrics.json` in `models/` or `data/` "
            "after evaluating trained weights. No placeholder metrics are shown.",
            icon=":material/info:",
        )
    else:
        scalar_keys = ["accuracy", "precision", "recall", "f1", "f1_score", "auc", "loss"]
        cols = st.columns(4)
        shown = 0
        for k in scalar_keys:
            if k in metrics and isinstance(metrics[k], (int, float)):
                with cols[shown % 4]:
                    val = metrics[k]
                    display = f"{val:.4f}" if k == "loss" else (f"{val * 100:.2f}%" if val <= 1 else f"{val:.4f}")
                    metric_tile(k.replace("_", " ").upper(), display, "From metrics.json")
                shown += 1
        if shown == 0:
            st.caption("metrics.json was found but did not contain recognized scalar metrics.")

        cm = metrics.get("confusion_matrix")
        if isinstance(cm, list) and cm:
            st.markdown("**Confusion Matrix (from metrics.json)**")
            figcm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred Real", "Pred Fake"],
                    y=["Actual Real", "Actual Fake"],
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                )
            )
            apply_plotly_theme(figcm)
            st.plotly_chart(figcm, width="content")

        with st.expander("Raw metrics.json"):
            st.code(json.dumps(metrics, indent=2, ensure_ascii=False), language="json")

