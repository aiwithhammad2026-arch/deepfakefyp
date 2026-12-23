"""Top header component with real read-only component status checks."""

from __future__ import annotations

import html
import sqlite3
from pathlib import Path

import streamlit as st

from backend.config import get_settings
from backend.detector import get_model_status

PAGE_SUBTITLES = {
    "Dashboard": "System status and recent detection activity.",
    "Overview": "System status and recent detection activity.",
    "Image Detection": "Upload an image and run a deepfake classification check.",
    "Image detection": "Upload an image and run a deepfake classification check.",
    "Video Detection": "Analyze a video using sampled frames and aggregated results.",
    "Video detection": "Analyze a video using sampled frames and aggregated results.",
    "Detection Results": "Detailed view of the most recent detection result.",
    "Detection results": "Detailed view of the most recent detection result.",
    "Analysis History": "Browse and manage previous detection records.",
    "Analysis history": "Browse and manage previous detection records.",
    "Analytics": "Charts and metrics based on real stored data and evaluation files.",
    "AI Assistant": "Ask questions about results and deepfake detection. Explanations only.",
    "AI assistant": "Ask questions about results and deepfake detection. Explanations only.",
    "Model Information": "Model details, preprocessing, limitations, and evaluation status.",
    "Model information": "Model details, preprocessing, limitations, and evaluation status.",
    "Reports": "Generated PDF reports for detection results.",
    "Settings": "Application preferences, configuration status, and data management.",
    "About": "Project overview, workflow, and responsible-use notes.",
}

PAGE_EYEBROWS = {
    "Dashboard": "DeepGuard AI",
    "Overview": "DeepGuard AI",
    "Image Detection": "Media analysis",
    "Image detection": "Media analysis",
    "Video Detection": "Media analysis",
    "Video detection": "Media analysis",
    "Detection Results": "Result review",
    "Detection results": "Result review",
    "Analysis History": "Records",
    "Analysis history": "Records",
    "Analytics": "Insights",
    "AI Assistant": "Explanation",
    "AI assistant": "Explanation",
    "Model Information": "Model",
    "Model information": "Model",
    "Reports": "Exports",
    "Settings": "Workspace",
    "About": "Product",
}


def _check_db_readonly(db_path: Path) -> tuple[bool, str]:
    """Check SQLite DB availability in strict read-only mode without creating or writing files."""
    if not db_path.exists():
        return False, "Database file not created yet."
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            conn.execute("SELECT 1").fetchone()
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='detections'"
            ).fetchone()
            if row is None:
                return False, "Database exists but detections table is not initialized."
        finally:
            conn.close()
        return True, "Database ready."
    except Exception as exc:  # noqa: BLE001
        return False, f"Database check failed ({type(exc).__name__})."


def _status_pill(label: str, state: str, dot_cls: str, reason: str) -> str:
    return (
        f'<span class="dd-status-pill" title="{html.escape(reason)}">'
        f'<span class="dd-status-dot {html.escape(dot_cls)}"></span>'
        f"<span>{html.escape(label)}: {html.escape(state)}</span>"
        f"</span>"
    )


def render_header(page_name: str) -> None:
    settings = get_settings()
    model_status = get_model_status()

    model_ok = bool(model_status.get("available", False))
    model_reason = str(model_status.get("message") or "Model loader not configured.")

    gemini_ok = bool(settings.gemini_configured)
    gemini_reason = "Gemini API key configured." if gemini_ok else "GEMINI_API_KEY is not set."

    db_ok, db_reason = _check_db_readonly(Path(settings.db_path))

    model_pill = _status_pill(
        "Model",
        "Ready" if model_ok else "Unavailable",
        "ok" if model_ok else "warn",
        model_reason,
    )
    gemini_pill = _status_pill(
        "Gemini",
        "Configured" if gemini_ok else "Unavailable",
        "ok" if gemini_ok else "warn",
        gemini_reason,
    )
    db_pill = _status_pill(
        "DB",
        "Ready" if db_ok else "Unavailable",
        "ok" if db_ok else "warn",
        db_reason,
    )

    subtitle = PAGE_SUBTITLES.get(page_name, "")
    eyebrow = PAGE_EYEBROWS.get(page_name, "Workspace")
    st.html(
        f"""<div class="dd-header">
  <div class="dd-header-main">
    <div class="dd-header-eyebrow">{html.escape(eyebrow)}</div>
    <p class="dd-header-title">{html.escape(page_name)}</p>
    <div class="dd-header-subtitle">{html.escape(subtitle)}</div>
  </div>
  <div class="dd-status-group">
    {model_pill}
    {gemini_pill}
    {db_pill}
  </div>
</div>"""
    )
