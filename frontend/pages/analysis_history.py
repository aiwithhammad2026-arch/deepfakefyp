"""Analysis History page - browse, search, filter, paginate, and delete records with confirmation."""

from __future__ import annotations

import html
import math

import streamlit as st

from backend.config import sanitize_error
from backend.database import count_detections, delete_detection, list_detections
from frontend.components.ui import (
    badge,
    confirmation_dialog,
    empty_state,
    error_state,
    loader,
    section_title,
)
from frontend.state import get_last_result, set_last_result

PAGE_SIZE = 10


def render() -> None:
    section_title("Detection History", "Real records stored in the local SQLite database.")

    # Filters
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    with f1:
        search = st.text_input("Search filename", placeholder="e.g. photo.jpg")
    with f2:
        media_filter = st.selectbox("Media type", ["All", "Image", "Video"])
    with f3:
        label_filter = st.selectbox("Label", ["All", "Real", "Fake", "Unavailable"])
    with f4:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        refresh = st.button("Refresh", width="stretch")

    if refresh:
        st.rerun()

    filter_sig = (search.strip(), media_filter, label_filter)
    if st.session_state.get("_history_filter_sig") != filter_sig:
        st.session_state["_history_filter_sig"] = filter_sig
        st.session_state["history_page"] = 1

    try:
        with loader("Loading detection history..."):
            total = count_detections(media_type=media_filter, label=label_filter, search=search)
            total_pages = max(1, math.ceil(total / PAGE_SIZE))

            if "history_page" not in st.session_state:
                st.session_state["history_page"] = 1
            st.session_state["history_page"] = min(max(1, st.session_state["history_page"]), total_pages)
            page = st.session_state["history_page"]

            offset = (page - 1) * PAGE_SIZE
            records = list_detections(
                limit=PAGE_SIZE,
                offset=offset,
                media_type=media_filter,
                label=label_filter,
                search=search,
            )
    except Exception as exc:  # noqa: BLE001
        error_state("Database query failed", f"Could not load analysis history ({sanitize_error(exc)}).")
        return

    st.caption(f"{total} record(s) found.")

    # Shared confirmation dialog for delete action
    del_id = st.session_state.get("confirm_delete_id")
    if del_id is not None:
        del_name = st.session_state.get("confirm_delete_filename", "")
        choice = confirmation_dialog(
            title="Confirm record deletion",
            message=f"Permanently delete record #{del_id} ({del_name}) from SQLite? This cannot be undone.",
            confirm_label="Delete permanently",
            cancel_label="Cancel",
            key=f"history_delete_{del_id}",
        )
        if choice == "confirm":
            try:
                ok = delete_detection(int(del_id))
                st.session_state["confirm_delete_id"] = None
                st.session_state.pop("confirm_delete_filename", None)
                if st.session_state.get("selected_result_id") == del_id:
                    st.session_state["selected_result_id"] = None
                last = get_last_result()
                if last and last.get("id") == del_id:
                    set_last_result(None)
                if ok:
                    st.toast(f"Record #{del_id} deleted.", icon=":material/check_circle:")
                else:
                    st.toast(f"Record #{del_id} was already removed.", icon=":material/info:")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                error_state("Delete failed", f"Could not delete record #{del_id} ({sanitize_error(exc)}).")
        elif choice == "cancel":
            st.session_state["confirm_delete_id"] = None
            st.session_state.pop("confirm_delete_filename", None)
            st.rerun()

    if not records:
        empty_state(
            "No records found",
            "No detection records match the current search/filters, or no analyses have been run yet.",
        )
        if not search.strip() and media_filter == "All" and label_filter == "All":
            if st.button("Analyze an Image", type="primary"):
                from frontend.navigation import get_page

                st.switch_page(get_page("Image detection"))
        return

    # Table header
    header = st.columns([0.6, 1.6, 1.5, 0.8, 0.9, 0.9, 0.9, 0.9])
    labels = ["ID", "Time (UTC)", "Filename", "Type", "Label", "Confidence", "View", "Delete"]
    for col, text in zip(header, labels):
        col.markdown(f"**{text}**")

    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)

    for r in records:
        row = st.columns([0.6, 1.6, 1.5, 0.8, 0.9, 0.9, 0.9, 0.9])
        row[0].write(str(r["id"]))
        row[1].write(str(r.get("created_at", "")).replace("T", " ").replace("+00:00", ""))
        row[2].write(str(r.get("filename", "")))
        row[3].write(str(r.get("media_type", "")).upper())
        label = str(r.get("label", "Unavailable"))
        kind = "real" if label == "Real" else "fake" if label == "Fake" else "unknown"
        row[4].markdown(badge(label, kind), unsafe_allow_html=True)
        conf = r.get("confidence")
        row[5].write(f"{conf:.1f}%" if isinstance(conf, (int, float)) else "Unavailable")

        if row[6].button("View", key=f"view_{r['id']}", width="stretch"):
            from frontend.navigation import get_page

            st.session_state["selected_result_id"] = r["id"]
            set_last_result(r)
            st.switch_page(get_page("Detection results"))

        if row[7].button("Delete", key=f"del_{r['id']}", width="stretch"):
            st.session_state["confirm_delete_id"] = r["id"]
            st.session_state["confirm_delete_filename"] = str(r.get("filename", ""))
            st.rerun()

    # Pagination
    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns([1, 2, 1])
    with p1:
        if st.button("Previous", disabled=(page <= 1), width="stretch"):
            st.session_state["history_page"] = page - 1
            st.rerun()
    with p2:
        st.markdown(
            f"<div style='text-align:center; color: var(--text-muted); padding-top:8px;'>Page {html.escape(str(page))} of {html.escape(str(total_pages))}</div>",
            unsafe_allow_html=True,
        )
    with p3:
        if st.button("Next", disabled=(page >= total_pages), width="stretch"):
            st.session_state["history_page"] = page + 1
            st.rerun()
