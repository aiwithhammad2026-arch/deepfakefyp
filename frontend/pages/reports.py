"""Reports page - generate, preview, and download PDF reports for saved detections."""

from __future__ import annotations

from datetime import datetime, timezone
import html
from pathlib import Path

import streamlit as st

from backend.config import get_settings, sanitize_error
from backend.database import get_detection, list_detections
from backend.reports import generate_pdf_report
from frontend.components.ui import empty_state, error_state, kv_block, loader, render_card, section_title


def _list_report_files() -> list[Path]:
    settings = get_settings()
    reports_dir = Path(settings.reports_dir)
    if not reports_dir.exists():
        return []
    files = [p for p in reports_dir.glob("*.pdf") if p.is_file()]

    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    files.sort(key=_mtime, reverse=True)
    return files


def _fmt_mtime(path: Path) -> str:
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return ts.strftime("%Y-%m-%d %H:%M UTC")


def render() -> None:
    section_title("Reports", "Generate, preview, and download PDF reports for detection records.")

    left, right = st.columns([1.05, 1.15], gap="large")

    with left:
        section_title("Generate Report", "Select a saved detection record from SQLite.")
        records: list[dict] = []
        db_err: str | None = None
        try:
            records = list_detections(limit=100)
        except Exception as exc:  # noqa: BLE001
            db_err = f"Could not load detection records ({sanitize_error(exc)})."

        if db_err:
            error_state("Database error", db_err)
        elif not records:
            empty_state(
                "No detection records",
                "Run an image analysis first. Reports are generated from real saved records in SQLite.",
            )
        else:
            options = {
                f"#{r['id']} | {str(r.get('media_type', '')).upper()} | {r.get('filename', '')} | {r.get('label', '')}": r["id"]
                for r in records
            }
            selected_label = st.selectbox("Detection record", list(options.keys()))
            selected_id = options[selected_label]

            if st.button("Generate PDF Report", type="primary", width="stretch"):
                try:
                    record = get_detection(int(selected_id))
                except Exception as exc:  # noqa: BLE001
                    record = None
                    error_state("Record load failed", f"Database error ({sanitize_error(exc)}).")

                if not record:
                    if not db_err:
                        error_state("Record not found", "The selected detection record could not be loaded.")
                else:
                    with loader("Generating PDF report..."):
                        ok, path, err = generate_pdf_report(record)
                    if ok:
                        st.success("Report generated successfully.")
                        st.session_state["preview_report_name"] = Path(path).name
                        if str(record.get("label", "")) == "Unavailable":
                            st.info(
                                "This record's verdict is Unavailable. The PDF states Unavailable clearly and includes the non-forensic-evidence notice.",
                                icon=":material/info:",
                            )
                        try:
                            pdf_bytes = Path(path).read_bytes()
                            st.download_button(
                                "Download generated report",
                                data=pdf_bytes,
                                file_name=Path(path).name,
                                mime="application/pdf",
                                width="stretch",
                            )
                        except Exception as exc:  # noqa: BLE001
                            error_state("File read failed", f"Report was saved, but could not be loaded ({type(exc).__name__}).")
                    else:
                        error_state("PDF generation failed", str(err or "Report generation failed."))

        st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
        section_title("Report Contents", "What each generated PDF includes.")
        kv_block(
            [
                ("Summary", "Result ID, timestamp, media type, filename, verdict (Real / Fake / Unavailable), confidence"),
                ("Status notice", "Explicit Unavailable notice when classifier did not produce a verdict"),
                ("System note", "Face fallback notice or availability message"),
                ("AI explanation", "Stored Gemini explanation when generated"),
                ("Metadata", "Technical fields saved with the record"),
                ("Disclaimer", "Model prediction only - not confirmed forensic evidence"),
            ]
        )

    with right:
        section_title("Saved Reports", "PDF files stored in data/reports/.")
        files = _list_report_files()
        if not files:
            empty_state("No reports yet", "Generated PDF reports will appear here for preview and download.")
            return

        for p in files[:20]:
            size_str = f"{p.stat().st_size / 1024:.1f} KB | {_fmt_mtime(p)}"
            render_card(
                body_html=(
                    f'<div style="font-size:13px; color:var(--text); font-weight:500; word-break:break-word;">{html.escape(p.name)}</div>'
                    f'<div style="font-size:12px; color:var(--text-muted); margin-top:4px;">{html.escape(size_str)}</div>'
                ),
                compact=True,
            )
            c_prev, c_dl = st.columns(2)
            with c_prev:
                if st.button("Preview", key=f"prev_{p.name}", width="stretch"):
                    st.session_state["preview_report_name"] = p.name
            with c_dl:
                try:
                    pdf_bytes = p.read_bytes()
                    st.download_button(
                        "Download",
                        data=pdf_bytes,
                        file_name=p.name,
                        mime="application/pdf",
                        key=f"dl_{p.name}",
                        width="stretch",
                    )
                except Exception:
                    st.caption("Unreadable file")

        if len(files) > 20:
            st.caption(f"Showing 20 of {len(files)} reports.")

    # PDF Preview section
    preview_name = st.session_state.get("preview_report_name")
    if preview_name:
        target = next((f for f in files if f.name == preview_name), None)
        if target is not None:
            st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
            h1, h2 = st.columns([4, 1])
            with h1:
                section_title("Report Preview", f"Viewing {target.name}")
            with h2:
                if st.button("Close preview", width="stretch"):
                    st.session_state["preview_report_name"] = None
                    st.rerun()
            try:
                pdf_bytes = target.read_bytes()
                kv_block(
                    [
                        ("Filename", target.name),
                        ("File size", f"{len(pdf_bytes) / 1024:.1f} KB"),
                        ("Modified", _fmt_mtime(target)),
                    ]
                )
                st.iframe(target, height=520, alt=f"PDF report preview for {target.name}")
                st.caption("If your browser blocks embedded PDF frames, use the Download button above to open the PDF locally.")
            except Exception as exc:  # noqa: BLE001
                error_state("Preview failed", f"Could not preview '{target.name}' ({sanitize_error(exc)}).")
