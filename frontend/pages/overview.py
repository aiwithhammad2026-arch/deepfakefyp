"""Overview page - real stats, recent analyses, system status."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from backend.config import get_settings, sanitize_error
from backend.database import get_stats, list_detections
from backend.detector import get_model_status
from backend.gemini_service import get_gemini_status
from frontend.components.ui import badge, empty_state, error_state, loader, metric_tile, render_card, section_title


def _fmt_dt(value: str | None) -> str:
    if not value:
        return "No analyses yet"
    return value.replace("T", " ").replace("+00:00", " UTC")


def render() -> None:
    model = get_model_status()
    gemini = get_gemini_status()
    settings = get_settings()

    stats: dict = {"total": 0, "real": 0, "fake": 0, "unavailable": 0, "avg_confidence": None, "last_analysis_at": None}
    recent: list[dict] = []
    db_ok = True
    db_err: str | None = None

    try:
        with loader("Loading overview metrics..."):
            stats = get_stats()
            recent = list_detections(limit=8)
    except Exception as exc:  # noqa: BLE001
        db_ok = False
        db_err = f"Could not load database metrics ({sanitize_error(exc)})."

    if db_err:
        error_state("Database error", db_err)

    st.html(
        f"""<div class="dd-hero">
  <p class="dd-hero-title">Verify media with confidence</p>
  <p class="dd-hero-sub">Analyze images and videos with an EfficientNet-based classifier, review clear confidence scores, and use Gemini for explanation only. Every result is stored locally for history, analytics, and reporting.</p>
  <div class="dd-hero-pills">
    <span class="dd-hero-pill">Real stored records: {html.escape(str(stats.get("total", 0)))}</span>
    <span class="dd-hero-pill">Last analysis: {html.escape(_fmt_dt(stats.get("last_analysis_at")))}</span>
    <span class="dd-hero-pill">Classifier decides - Gemini explains</span>
  </div>
</div>"""
    )

    # Top metrics (real data only)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_tile("Total Analyses", str(stats["total"]), "All-time records in database")
    with c2:
        metric_tile("Real Results", str(stats["real"]), "Classifier label: Real")
    with c3:
        metric_tile("Fake Results", str(stats["fake"]), "Classifier label: Fake")
    with c4:
        avg = f"{stats['avg_confidence']:.1f}%" if stats["avg_confidence"] is not None else "Unavailable"
        metric_tile("Avg. Confidence", avg, "Across results with confidence")

    st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)

    left, right = st.columns([2, 1], gap="large")

    with left:
        section_title("Recent Analyses", "Latest detection records from the local database.")
        if not recent:
            empty_state(
                "No analyses yet",
                "Run an image or video detection to see results here. All statistics on this page are based on real stored records.",
            )
        else:
            rows = []
            for r in recent:
                conf = f"{r['confidence']:.1f}%" if isinstance(r.get("confidence"), (int, float)) else "Unavailable"
                rows.append(
                    {
                        "ID": r["id"],
                        "Time (UTC)": _fmt_dt(r.get("created_at")),
                        "Type": str(r.get("media_type", "")).upper(),
                        "File": r.get("filename", ""),
                        "Label": r.get("label", ""),
                        "Confidence": conf,
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)
            st.caption("Showing up to 8 most recent records. See Analysis history for full search and filters.")

            # Real distribution chart from stored stats (no fake values).
            chart_rows = [
                {"Label": "Real", "Count": int(stats.get("real", 0))},
                {"Label": "Fake", "Count": int(stats.get("fake", 0))},
                {"Label": "Unavailable", "Count": int(stats.get("unavailable", 0))},
            ]
            import pandas as pd
            import plotly.express as px
            from frontend.components.ui import apply_plotly_theme

            fig = px.bar(
                pd.DataFrame(chart_rows),
                x="Label",
                y="Count",
                color="Label",
                color_discrete_map={"Real": "#31A24C", "Fake": "#E53935", "Unavailable": "#8A8D91"},
                text="Count",
            )
            fig.update_layout(showlegend=False, yaxis_title="Records", xaxis_title="")
            fig.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(apply_plotly_theme(fig, "Detection outcome distribution (real records)"), width="stretch")

    with right:
        section_title("System Status", "Live configuration and component availability.")
        model_label = "Available" if model.get("available") else "Unavailable"
        model_kind = "real" if model.get("available") else "warn"
        gemini_label = "Configured" if gemini.get("configured") else "Unavailable"
        gemini_kind = "real" if gemini.get("configured") else "warn"
        db_exists = db_ok and Path(settings.db_path).exists()
        db_label = "Ready" if db_exists else "Unavailable"
        db_kind = "real" if db_exists else "warn"

        status_rows = (
            f'<div class="kv-row"><span class="kv-key">Classifier model</span><span class="kv-val">{badge(model_label, model_kind)}</span></div>'
            f'<div class="kv-row"><span class="kv-key">Model name</span><span class="kv-val">{html.escape(str(model.get("model_name", "EfficientNetB0")))}</span></div>'
            f'<div class="kv-row"><span class="kv-key">Gemini API</span><span class="kv-val">{badge(gemini_label, gemini_kind)}</span></div>'
            f'<div class="kv-row"><span class="kv-key">Database</span><span class="kv-val">{badge(db_label, db_kind)}</span></div>'
            f'<div class="kv-row"><span class="kv-key">Last analysis</span><span class="kv-val">{html.escape(_fmt_dt(stats.get("last_analysis_at")))}</span></div>'
        )
        render_card(body_html=status_rows, compact=True)

        if not model.get("available"):
            st.warning(
                str(model.get("message") or "Model weights unavailable.") + " Predictions will be marked Unavailable until connected.",
                icon=":material/warning:",
            )
        if not gemini.get("configured"):
            st.info(
                "Gemini is not configured. Set `GEMINI_API_KEY` in `.env` to enable AI explanations and assistant chat.",
                icon=":material/info:",
            )

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        section_title("Quick Actions", "Go to a common task.")
        qa1, qa2 = st.columns(2)
        with qa1:
            if st.button("Open Image Detection", width="stretch", icon=":material/image:"):
                from frontend.navigation import get_page

                st.switch_page(get_page("Image detection"))
            if st.button("View History", width="stretch", icon=":material/history:"):
                from frontend.navigation import get_page

                st.switch_page(get_page("Analysis history"))
        with qa2:
            if st.button("Open Video Detection", width="stretch", icon=":material/movie:"):
                from frontend.navigation import get_page

                st.switch_page(get_page("Video detection"))
            if st.button("Open Reports", width="stretch", icon=":material/description:"):
                from frontend.navigation import get_page

                st.switch_page(get_page("Reports"))
