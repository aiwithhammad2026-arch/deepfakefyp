"""Detection Results page - full detail of a selected or latest detection record."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from backend.config import display_path, sanitize_error
from backend.database import get_detection, list_detections, update_explanation
from backend.gemini_service import generate_explanation, get_gemini_status
from backend.reports import generate_pdf_report
from frontend.components.ui import (
    badge,
    empty_state,
    error_state,
    kv_block,
    loader,
    render_card,
    section_title,
)
from frontend.state import get_last_result, set_last_result


def _load_selected_record() -> tuple[dict | None, str | None]:
    """Load selected record from DB first, else fallback to session last_result."""
    sel_id = st.session_state.get("selected_result_id")
    if sel_id is not None:
        try:
            rec = get_detection(int(sel_id))
            if rec:
                return rec, None
        except Exception as exc:  # noqa: BLE001
            return None, f"Could not load record #{sel_id} from database ({sanitize_error(exc)})."
    return get_last_result(), None


def render() -> None:
    section_title("Result Detail", "View classifier output, technical metadata, Gemini explanation, and PDF export.")

    recent: list[dict] = []
    db_list_err: str | None = None
    try:
        recent = list_detections(limit=50)
    except Exception as exc:  # noqa: BLE001
        db_list_err = f"Could not query saved records ({sanitize_error(exc)})."

    if db_list_err:
        error_state("Database error", db_list_err)

    options: dict[str, int | None] = {"(Use last result in session)": None}
    for r in recent:
        opt_label = f"#{r['id']} | {str(r.get('media_type', '')).upper()} | {r.get('filename', '')} | {r.get('label', '')}" 
        options[opt_label] = r["id"]

    sel_id = st.session_state.get("selected_result_id")
    default_index = 0
    if sel_id is not None:
        for idx, val in enumerate(options.values()):
            if val == sel_id:
                default_index = idx
                break

    col_sel, col_btn = st.columns([3, 1])
    with col_sel:
        choice = st.selectbox("Select a record", list(options.keys()), index=default_index)
    with col_btn:
        st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
        if st.button("Load", width="stretch"):
            st.session_state["selected_result_id"] = options[choice]
            st.rerun()

    record, load_err = _load_selected_record()
    if load_err:
        error_state("Record load failed", load_err)
        return

    if not record:
        empty_state(
            "No result to display",
            "Run an Image Detection check first, or select a saved record once detections exist in SQLite.",
        )
        if st.button("Go to Image Detection", type="primary"):
            from frontend.navigation import get_page

            st.switch_page(get_page("Image detection"))
        return

    label = str(record.get("label", "Unavailable"))
    conf = record.get("confidence")
    conf_text = f"{conf:.2f}%" if isinstance(conf, (int, float)) else "Unavailable"
    kind = "real" if label == "Real" else "fake" if label == "Fake" else "unknown"
    gemini_status = get_gemini_status()

    top_l, top_r = st.columns([1.4, 1], gap="large")
    with top_l:
        card_html = (
            '<div style="display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px;">'
            "  <div>"
            '    <div class="dd-card-title" style="margin-bottom:4px;">Classification Result</div>'
            f'    <div class="muted">Verdict: <strong>{html.escape(label)}</strong> (EfficientNetB0 - Gemini does not decide this label)</div>'
            "  </div>"
            f"  {badge(label, kind)}"
            "</div>"
            f'<div class="dd-metric-value" style="font-size:36px; margin-bottom:6px;">{html.escape(conf_text)}</div>'
            '<div class="muted">Confidence</div>'
        )
        render_card(body_html=card_html)

        msg = record.get("message")
        if msg:
            (st.warning if label == "Unavailable" else st.info)(msg)

        st.caption("Notice: A model prediction is not confirmed forensic evidence.")

        section_title("AI Explanation (Gemini)", "Optional Gemini explanation based on the classifier output.")
        if record.get("explanation"):
            st.markdown(record["explanation"])
        elif not gemini_status.get("configured"):
            render_card(
                body_html=(
                    '<div class="kv-row"><span class="kv-key">Gemini explanation</span>'
                    f'<span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
                ),
                compact=True,
            )
            st.caption("Gemini is Unavailable because GEMINI_API_KEY is not configured.")
        else:
            st.caption("No explanation generated for this record yet.")
            if st.button("Generate Explanation", type="primary"):
                with loader("Generating Gemini explanation..."):
                    resp = generate_explanation(record)
                if resp.get("ok"):
                    record["explanation"] = resp["text"]
                    if record.get("id") is not None:
                        try:
                            update_explanation(int(record["id"]), resp["text"])
                        except Exception as exc:  # noqa: BLE001
                            st.warning(f"Generated explanation, but could not persist to SQLite ({type(exc).__name__}).")
                    set_last_result(record)
                    st.rerun()
                else:
                    error_state("Gemini explanation unavailable", str(resp.get("error") or "Unknown error."))

    with top_r:
        meta = record.get("meta") or {}
        if "face_detected" in meta:
            if meta.get("face_detected"):
                face_mode = "Primary face cropped"
            elif meta.get("fallback_reason") == "detector_unavailable":
                face_mode = "Full-image fallback (face detector unavailable)"
            else:
                face_mode = "Full-image fallback (no face detected)"
        else:
            face_mode = "Unavailable"

        section_title("Technical Summary", "Stored record fields.")
        kv_block(
            [
                ("Record ID", str(record.get("id") if record.get("id") is not None else "Not saved")),
                ("Created (UTC)", str(record.get("created_at", "N/A")).replace("T", " ").replace("+00:00", " UTC")),
                ("Media type", str(record.get("media_type", "N/A")).upper()),
                ("Filename", str(record.get("filename", "N/A"))),
                ("Label", label),
                ("Confidence", conf_text),
                ("Face handling", face_mode),
                ("Model", str(record.get("model_name", "N/A"))),
            ]
        )

        section_title("Report", "Generate a PDF report for this result.")
        if st.button("Generate PDF Report", width="stretch"):
            with loader("Generating PDF report..."):
                ok, path, err = generate_pdf_report(record)
            if ok:
                st.success("Report generated.")
                st.caption(f"Saved to: {display_path(path)}")
                try:
                    with open(path, "rb") as f:
                        st.download_button(
                            "Download PDF",
                            data=f.read(),
                            file_name=Path(path).name,
                            mime="application/pdf",
                            width="stretch",
                        )
                except Exception as exc:  # noqa: BLE001
                    error_state("PDF download failed", f"Report was saved, but could not be read ({type(exc).__name__}).")
            else:
                error_state("PDF generation failed", str(err or "Failed to generate report."))

    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    section_title("Metadata (raw)", "Stored metadata for transparency and debugging.")
    if meta:
        st.code(json.dumps(meta, indent=2, ensure_ascii=False), language="json")
    else:
        st.caption("No metadata available for this record.")
