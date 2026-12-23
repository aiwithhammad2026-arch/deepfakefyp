"""Optional password gate for the Streamlit app.

When APP_PASSWORD is not set, the app runs in local-only mode (the server binds to
localhost via .streamlit/config.toml). When APP_PASSWORD is set, every page requires
the password before any page or database action runs.
"""

from __future__ import annotations

import logging

import streamlit as st

from backend.security import LOGIN_LIMITER, is_auth_configured, verify_app_password

logger = logging.getLogger(__name__)


def require_auth() -> bool:
    """Return True when the current session may use the app.

    If authentication is required and not yet satisfied, render the login form and
    return False. The caller must stop rendering the app in that case.
    """
    if not is_auth_configured():
        return True
    if st.session_state.get("_authenticated") is True:
        return True

    st.markdown(
        """
        <div style="max-width:520px;margin:5vh auto 0 auto;">
          <div class="dd-card" style="padding:28px 28px 22px 28px;">
            <div class="dd-header-eyebrow">Secure access</div>
            <p class="dd-card-title" style="font-size:28px;margin-bottom:8px;">Sign in</p>
            <p class="dd-card-subtitle" style="margin-bottom:0;">This deployment is password-protected. Enter the APP_PASSWORD configured on the server.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, center, right = st.columns([1, 1.2, 1])
    with center:
        with st.form("login_form", clear_on_submit=False):
            password = st.text_input("Password", type="password", placeholder="Enter application password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")

    if submitted:
        if not password:
            st.error("Enter the password.")
        elif not LOGIN_LIMITER.allow("login"):
            st.error("Too many login attempts. Please wait a minute and try again.")
        elif verify_app_password(password):
            st.session_state["_authenticated"] = True
            st.rerun()
        else:
            logger.warning("Failed login attempt")
            st.error("Incorrect password.")

        st.caption(
            "Password protection is enabled for this deployment. Never share the password or commit "
            "it to source control. After signing in, this session stays unlocked until the page is reloaded."
        )
    return False
