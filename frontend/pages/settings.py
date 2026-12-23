"""Settings page - theme status, Gemini API key status, DB info, and history management."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

from backend.config import display_path, get_settings, sanitize_error
from backend.database import clear_all_detections, get_stats
from backend.detector import get_model_status
from backend.face import get_face_detector_status
from backend.gemini_service import get_gemini_status
from backend.reports import delete_all_reports
from backend.security import is_auth_configured
from frontend.components.ui import (
    badge,
    confirmation_dialog,
    error_state,
    kv_block,
    kv_row,
    loader,
    render_card,
    section_title,
)
from frontend.state import get_theme, set_last_result


def render() -> None:
    settings = get_settings()
    model = get_model_status()
    gemini = get_gemini_status()
    face_status = get_face_detector_status()

    db_error: str | None = None
    stats: dict = {"total": 0, "last_analysis_at": None}
    try:
        stats = get_stats()
    except Exception as exc:  # noqa: BLE001
        db_error = f"Could not read database statistics ({sanitize_error(exc)})."

    left, right = st.columns(2, gap="large")

    with left:
        section_title("Appearance", "Controlled via Streamlit's native Appearance setting.")
        theme = get_theme()
        render_card(body_html=kv_row("Current theme", theme.capitalize()), compact=True)
        st.caption("Use the top-right menu (Settings > Appearance) to switch between Dark, Light, and System themes.")

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        section_title("Gemini API Status", "Configuration status only. The API key is never displayed.")
        gemini_ok = bool(gemini.get("configured"))
        gemini_label = "Configured" if gemini_ok else "Unavailable"
        gemini_kind = "real" if gemini_ok else "warn"
        key_status = "Configured (hidden)" if gemini_ok else "Not set"
        gemini_rows = (
            f'<div class="kv-row"><span class="kv-key">Status</span><span class="kv-val">{badge(gemini_label, gemini_kind)}</span></div>'
            f'<div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">{html.escape(str(settings.gemini_model))}</span></div>'
            f'<div class="kv-row"><span class="kv-key">GEMINI_API_KEY</span><span class="kv-val">{html.escape(key_status)}</span></div>'
        )
        render_card(body_html=gemini_rows, compact=True)
        st.info(
            "Set `GEMINI_API_KEY` in a local `.env` file or environment variable. "
            "Never paste API keys into the UI or commit `.env` to source control.",
            icon=":material/key:",
        )

        section_title("Model Configuration", "Classifier weights and runtime status.")
        model_ok = bool(model.get("available"))
        model_label = "Available" if model_ok else "Unavailable"
        kv_block(
            [
                ("Status", model_label),
                ("Model name", str(model.get("model_name", "EfficientNetB0"))),
                ("Configured path", display_path(settings.model_path)),
                ("Weights found", "Yes" if model.get("weights_present") else "No"),
                ("Face detector", "Ready" if face_status.get("available") else "Unavailable"),
            ]
        )
        st.caption(str(model.get("message", "")))

    with right:
        section_title("Database", "Local SQLite storage for detection history.")
        if db_error:
            error_state("Database error", db_error)
        else:
            db_path = Path(settings.db_path)
            db_exists = db_path.exists()
            db_size = f"{db_path.stat().st_size / 1024:.1f} KB" if db_exists else "Not created yet"
            kv_block(
                [
                    ("Database path", display_path(db_path)),
                    ("Exists", "Yes" if db_exists else "No"),
                    ("File size", db_size),
                    ("Total records", str(stats.get("total", 0))),
                    ("Last analysis", str(stats.get("last_analysis_at") or "None")),
                ]
            )

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        section_title("Data Management", "Destructive actions require confirmation.")

        total_records = int(stats.get("total", 0))
        if total_records == 0 and not db_error:
            st.caption("Detection history is already empty (0 records).")

        if st.button(
            "Clear all history",
            type="secondary",
            width="stretch",
            disabled=(total_records == 0 and not db_error),
        ):
            st.session_state["confirm_clear_history"] = True
            st.rerun()

        if st.session_state.get("confirm_clear_history"):
            choice = confirmation_dialog(
                title="Clear all detection history and reports?",
                message=(
                    f"This will permanently delete all {total_records} record(s) from SQLite and all "
                    "generated PDF reports. This cannot be undone."
                ),
                confirm_label="Delete all records and reports",
                cancel_label="Cancel",
                key="settings_clear_history",
            )
            if choice == "confirm":
                try:
                    with loader("Clearing detection history and reports..."):
                        deleted = clear_all_detections()
                        reports_deleted = delete_all_reports()
                    st.session_state["confirm_clear_history"] = False
                    st.session_state["confirm_delete_id"] = None
                    st.session_state["selected_result_id"] = None
                    st.session_state["preview_report_name"] = None
                    set_last_result(None)
                    st.toast(
                        f"History cleared. {deleted} record(s) and {reports_deleted} report(s) deleted.",
                        icon=":material/check_circle:",
                    )
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    error_state("Clear history failed", f"Could not clear records ({sanitize_error(exc)}).")
            elif choice == "cancel":
                st.session_state["confirm_clear_history"] = False
                st.rerun()

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        section_title("Runtime Info", "Non-sensitive environment details.")
        kv_block(
            [
                ("Python", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"),
                ("Reports folder", display_path(settings.reports_dir)),
                (
                    "Access mode",
                    "Password gate enabled" if is_auth_configured() else "Local-only (no APP_PASSWORD set)",
                ),
            ]
        )
