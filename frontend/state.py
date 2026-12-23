"""Session state initialization and helpers."""

from __future__ import annotations

import copy

import streamlit as st

DEFAULTS: dict[str, object] = {
    "last_result": None,  # dict with detection result, or None
    "chat_messages": [],  # AI assistant chat history (session only)
    "confirm_delete_id": None,
}


def init_state() -> None:
    """Initialize session state defaults (fresh copies, never shared mutable objects)."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = copy.deepcopy(value)


def get_theme() -> str:
    """Return the active theme ('dark' or 'light') from Streamlit's theme context."""
    theme_obj = getattr(st.context, "theme", None)
    theme_type = str(getattr(theme_obj, "type", "") or "").lower() if theme_obj is not None else ""
    base = str(getattr(theme_obj, "base", "") or "").lower() if theme_obj is not None else ""
    if theme_type == "dark":
        return "dark"
    if theme_type == "light":
        return "light"
    if base == "dark":
        return "dark"
    return "light"


def set_last_result(result: dict | None) -> None:
    st.session_state["last_result"] = result


def get_last_result() -> dict | None:
    return st.session_state.get("last_result")
