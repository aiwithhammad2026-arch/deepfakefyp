"""Reusable UI components (cards, badges, states, loader, confirmation dialog, Plotly theme)."""

from __future__ import annotations

import html
from contextlib import contextmanager
from typing import Any, Iterator, Literal

import streamlit as st

from backend.config import sanitize_error
from frontend.state import get_theme

BadgeKind = Literal["real", "fake", "unknown", "warn"]


def badge(label: str, kind: BadgeKind = "unknown") -> str:
    """Return escaped badge HTML with explicit text label."""
    safe = html.escape(str(label))
    cls = {
        "real": "dd-badge-real",
        "fake": "dd-badge-fake",
        "unknown": "dd-badge-unknown",
        "warn": "dd-badge-warn",
    }.get(kind, "dd-badge-unknown")
    return f'<span class="dd-badge {cls}">{safe}</span>'


def render_badge(label: str, kind: BadgeKind = "unknown") -> None:
    st.markdown(badge(label, kind), unsafe_allow_html=True)


def card(
    title: str | None = None,
    subtitle: str | None = None,
    body: str | None = None,
    *,
    body_html: str | None = None,
    compact: bool = False,
) -> str:
    """Return a card HTML block. Plain-text arguments are escaped; body_html must already be escaped."""
    cls = "dd-card dd-card-compact" if compact else "dd-card"
    t = f'<p class="dd-card-title">{html.escape(str(title))}</p>' if title else ""
    sub = f'<p class="dd-card-subtitle">{html.escape(str(subtitle))}</p>' if subtitle else ""
    if body_html is not None:
        content = f"<div>{body_html}</div>"
    elif body is not None:
        content = f"<div>{html.escape(str(body))}</div>"
    else:
        content = ""
    return f"""<div class="{cls}">
  {t}
  {sub}
  {content}
</div>"""


def render_card(
    title: str | None = None,
    subtitle: str | None = None,
    body: str | None = None,
    *,
    body_html: str | None = None,
    compact: bool = False,
) -> None:
    st.html(card(title, subtitle, body, body_html=body_html, compact=compact))


def metric_tile(label: str, value: str, delta: str | None = None) -> None:
    """Render an escaped metric tile."""
    delta_html = f'<div class="dd-metric-delta">{html.escape(str(delta))}</div>' if delta else ""
    st.markdown(
        f"""<div class="dd-metric">
  <div class="dd-metric-label">{html.escape(str(label))}</div>
  <div class="dd-metric-value">{html.escape(str(value))}</div>
  {delta_html}
</div>""",
        unsafe_allow_html=True,
    )


def empty_state(title: str, description: str) -> None:
    st.markdown(
        f"""<div class="dd-empty">
  <div class="dd-empty-title">{html.escape(str(title))}</div>
  <div class="dd-empty-desc">{html.escape(str(description))}</div>
</div>""",
        unsafe_allow_html=True,
    )


def error_state(title: str, description: str) -> None:
    # Defense in depth: never surface local host/project paths in error text.
    st.error(f"**{title}**  \n{sanitize_error(description, limit=600)}")


def info_state(message: str) -> None:
    st.info(message)


def loading_state(message: str = "Loading...") -> None:
    """Render a consistent inline loading state block."""
    st.markdown(
        f"""<div class="dd-loader-box" role="status" aria-live="polite">
  <span>{html.escape(str(message))}</span>
</div>""",
        unsafe_allow_html=True,
    )


@contextmanager
def loader(message: str = "Working...") -> Iterator[None]:
    """Shared spinner wrapper for long-running actions."""
    with st.spinner(message):
        yield


def confirmation_dialog(
    *,
    title: str,
    message: str,
    confirm_label: str = "Confirm",
    cancel_label: str = "Cancel",
    key: str = "confirm_dialog",
) -> Literal["confirm", "cancel"] | None:
    """Shared confirmation dialog component (returns 'confirm', 'cancel', or None)."""
    st.markdown(
        f"""<div class="dd-confirm-box">
  <div class="dd-card-title" style="margin-bottom:4px;">{html.escape(str(title))}</div>
  <div class="dd-card-subtitle" style="margin-bottom:0;">{html.escape(str(message))}</div>
</div>""",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button(confirm_label, key=f"{key}_yes", type="primary", width="stretch"):
            return "confirm"
    with c2:
        if st.button(cancel_label, key=f"{key}_no", width="stretch"):
            return "cancel"
    return None


def kv_row(key: str, value: str) -> str:
    return (
        f'<div class="kv-row"><span class="kv-key">{html.escape(str(key))}</span>'
        f'<span class="kv-val">{html.escape(str(value))}</span></div>'
    )


def kv_block(rows: list[tuple[str, str]]) -> None:
    inner = "".join(kv_row(k, v) for k, v in rows)
    st.markdown(f'<div class="dd-card dd-card-compact">{inner}</div>', unsafe_allow_html=True)


def section_title(title: str, subtitle: str | None = None) -> None:
    sub = f'<p class="dd-card-subtitle">{html.escape(str(subtitle))}</p>' if subtitle else ""
    st.markdown(
        f'<p class="dd-card-title" style="margin-bottom:4px;">{html.escape(str(title))}</p>{sub}',
        unsafe_allow_html=True,
    )


def confidence_label(confidence: float | None) -> tuple[str, BadgeKind]:
    """Map confidence to a display label. Confidence is 0-100."""
    if confidence is None:
        return ("Unavailable", "unknown")
    return (f"{confidence:.1f}%", "unknown")


def apply_plotly_theme(fig: Any, title: str = "") -> Any:
    """Apply the active design-system theme to Plotly charts."""
    theme = get_theme()
    if theme == "light":
        text_color = "#1C1E21"
        muted_color = "#65676B"
        grid_color = "rgba(101, 103, 107, 0.14)"
        accent = "#1877F2"
        success = "#31A24C"
        danger = "#E53935"
        hover_bg = "#FFFFFF"
    else:
        text_color = "#F5F7FA"
        muted_color = "#AAB3C2"
        grid_color = "rgba(170, 179, 194, 0.16)"
        accent = "#3985F7"
        success = "#22C55E"
        danger = "#EF4444"
        hover_bg = "#1D2430"

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=text_color, family="Inter, sans-serif")) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=muted_color),
        colorway=[accent, success, danger, "#F59E0B", "#8B5CF6", "#14B8A6"],
        margin=dict(l=16, r=16, t=48 if title else 20, b=16),
        hoverlabel=dict(bgcolor=hover_bg, font_size=12, font_family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=muted_color, size=12),
        ),
    )
    fig.update_xaxes(gridcolor=grid_color, zeroline=False, tickfont=dict(color=muted_color), title_font=dict(color=text_color))
    fig.update_yaxes(gridcolor=grid_color, zeroline=False, tickfont=dict(color=muted_color), title_font=dict(color=text_color))
    return fig
