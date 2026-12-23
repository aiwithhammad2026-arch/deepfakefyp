"""Deepfake Detection System - Streamlit entry point.

Run: streamlit run app.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from backend.config import display_path
from backend.database import init_db
from backend.logging_config import configure_logging
from frontend.components.auth import require_auth
from frontend.components.header import render_header
from frontend.components.sidebar import render_sidebar_brand, render_sidebar_footer
from frontend.navigation import PAGES
from frontend.state import init_state

logger = logging.getLogger(__name__)

THEME_TOKENS = {
    "dark": {
        "bg": "#101318",
        "surface": "#1D2430",
        "surface-2": "#232C3A",
        "border": "#303846",
        "text": "#F5F7FA",
        "text-muted": "#AAB3C2",
        "icon": "#AAB3C2",
        "accent": "#3985F7",
        "accent-soft": "rgba(57, 133, 247, 0.14)",
        "success": "#22C55E",
        "success-soft": "rgba(34, 197, 94, 0.14)",
        "danger": "#EF4444",
        "danger-soft": "rgba(239, 68, 68, 0.14)",
        "warning": "#F59E0B",
        "warning-soft": "rgba(245, 158, 11, 0.14)",
        "shadow": "0 2px 10px rgba(0, 0, 0, 0.32)",
        "sidebar-bg": "#171B23",
        "btn-primary-text": "#FFFFFF",
    },
    "light": {
        "bg": "#F0F2F5",
        "surface": "#FFFFFF",
        "surface-2": "#F7F8FA",
        "border": "#E4E6EB",
        "text": "#1C1E21",
        "text-muted": "#65676B",
        "icon": "#606770",
        "accent": "#1877F2",
        "accent-soft": "#E7F3FF",
        "success": "#31A24C",
        "success-soft": "#EAF7EE",
        "danger": "#E53935",
        "danger-soft": "#FDEBEC",
        "warning": "#D97706",
        "warning-soft": "#FFF8E6",
        "shadow": "0 1px 2px rgba(0, 0, 0, 0.08), 0 2px 8px rgba(0, 0, 0, 0.06)",
        "sidebar-bg": "#FFFFFF",
        "btn-primary-text": "#FFFFFF",
    },
}


def load_css() -> None:
    """Load the design-system CSS and inject tokens for the active theme."""
    css_path = Path(__file__).resolve().parent / "frontend" / "styles" / "theme.css"
    try:
        css = css_path.read_text(encoding="utf-8")
    except OSError:
        st.warning(f"Theme file not found: {display_path(css_path)}. Using default Streamlit styling.")
        return

    try:
        theme_type = str(getattr(st.context.theme, "type", "") or "").lower()
        base = str(getattr(st.context.theme, "base", "") or "").lower()
    except Exception:  # noqa: BLE001 - theme context is unavailable outside a browser session
        theme_type, base = "", ""
    # Respect the user's explicit theme selection first; fall back to base, then light.
    # This prevents light/dark token mismatch (the root cause of faded sidebar text).
    if theme_type == "dark":
        resolved = "dark"
    elif theme_type == "light":
        resolved = "light"
    elif base == "dark":
        resolved = "dark"
    else:
        resolved = "light"
    tokens = THEME_TOKENS.get(resolved, THEME_TOKENS["light"])
    token_css = ":root {" + "".join(f"--{name}: {value};" for name, value in tokens.items()) + "--font: 'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;}"
    st.html(f"<style>{token_css}\n{css}</style>")


def main() -> None:
    st.set_page_config(
        page_title="Deepfake Detection System",
        page_icon=":material/shield:",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "About": "AI-Powered Deepfake Detection System (FYP). The classifier decides Real/Fake; Gemini explains results only.",
        },
    )

    configure_logging()
    init_state()
    load_css()

    # Optional password gate. Without APP_PASSWORD the server is local-only (localhost bind).
    if not require_auth():
        return

    try:
        init_db()  # create data/detections.db on first run so the header shows DB: Ready
    except Exception:  # noqa: BLE001 - pages show their own database errors
        logger.exception("Database initialization failed")
    render_sidebar_brand()

    page = st.navigation(PAGES, position="sidebar")
    render_sidebar_footer()
    render_header(page.title)
    page.run()


if __name__ == "__main__":
    main()
