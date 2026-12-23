"""Sidebar brand and footer components.

Navigation itself is handled natively by ``st.navigation`` in app.py.
"""

from __future__ import annotations

import html

import streamlit as st

from pathlib import Path

from backend.config import get_settings
from backend.detector import get_model_status
from backend.security import is_auth_configured


def render_sidebar_brand() -> None:
    """Render the product brand above the native navigation links."""
    with st.sidebar:
        st.html(
            """
            <div class="dd-brand">
              <div class="dd-brand-mark" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <defs>
                    <linearGradient id="dgShield" x1="5" y1="3" x2="19" y2="21" gradientUnits="userSpaceOnUse">
                      <stop stop-color="#1877F2"/>
                      <stop offset="1" stop-color="#42A5F5"/>
                    </linearGradient>
                  </defs>
                  <path d="M12 2.5 20 5.6v5.9c0 4.85-3.22 8.41-8 10.9-4.78-2.49-8-6.05-8-10.9V5.6L12 2.5Z" fill="url(#dgShield)" fill-opacity="0.14" stroke="url(#dgShield)" stroke-width="1.5"/>
                  <path d="M12 6.2 16.6 8v3.35c0 2.8-1.84 4.9-4.6 6.45-2.76-1.55-4.6-3.65-4.6-6.45V8L12 6.2Z" fill="url(#dgShield)" fill-opacity="0.12"/>
                  <path d="m9.35 12.1 1.75 1.8 3.7-3.95" stroke="#1877F2" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
              </div>
              <div class="dd-brand-text">
                <p class="dd-brand-title">DeepGuard AI</p>
                <p class="dd-brand-sub">AI-Powered Media Authenticity Platform</p>
              </div>
            </div>
            """
        )


def render_sidebar_footer() -> None:
    """Render system status and sign-out below navigation."""
    model = get_model_status()
    model_ok = bool(model.get("available"))
    model_label = "Available" if model_ok else "Unavailable"
    model_dot = "ok" if model_ok else "warn"

    settings = get_settings()
    db_path = Path(settings.db_path)
    db_ok = db_path.exists()
    db_label = "Connected" if db_ok else "Not ready"
    db_dot = "ok" if db_ok else "warn"

    with st.sidebar:
        st.html(
            f"""
            <div class="dd-sidebar-footer">
              <div class="dd-sidebar-footer-title">System Status</div>
              <div class="dd-sidebar-status-row">
                <span class="dd-sidebar-status-label">Model</span>
                <span class="dd-sidebar-status-value"><span class="dd-status-dot {model_dot}"></span>{html.escape(model_label)}</span>
              </div>
              <div class="dd-sidebar-status-row">
                <span class="dd-sidebar-status-label">Database</span>
                <span class="dd-sidebar-status-value"><span class="dd-status-dot {db_dot}"></span>{html.escape(db_label)}</span>
              </div>
            </div>
            """
        )
        if is_auth_configured():
            st.markdown('<div class="dd-sidebar-actions">', unsafe_allow_html=True)
            if st.button("Sign Out", width="stretch", key="sidebar_sign_out", icon=":material/logout:"):
                st.session_state.clear()
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
