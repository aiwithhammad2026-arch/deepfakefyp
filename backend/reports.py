"""PDF report generation.

Generates a simple, honest PDF report from a detection record.
"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
from typing import Any

from backend.config import ensure_runtime_dirs, get_settings, sanitize_error

logger = logging.getLogger(__name__)


def _safe_filename(name: str) -> str:
    keep = [c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name]
    out = "".join(keep).strip("._") or "report"
    return out[:80]


def _escape_xml(text: str) -> str:
    """Escape text for ReportLab Paragraph XML markup."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def _fmt_meta_value(value: Any, limit: int = 1200) -> str:
    """Readable, length-limited text for a metadata value (lists become 'a, b, c')."""
    if isinstance(value, (list, tuple)):
        text = ", ".join(str(v) for v in value)
    elif isinstance(value, dict):
        text = ", ".join(f"{k}={v}" for k, v in value.items())
    else:
        text = str(value)
    return text if len(text) <= limit else text[:limit] + " ... (truncated)"


def generate_pdf_report(record: dict[str, Any]) -> tuple[bool, str, str | None]:
    """Generate a PDF report for a detection record.

    Returns (ok, path_or_empty, error).
    """
    ensure_runtime_dirs()
    settings = get_settings()
    reports_dir = Path(settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    try:
        from reportlab.lib import colors  # type: ignore
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore
        from reportlab.lib.units import mm  # type: ignore
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # type: ignore
    except Exception as exc:
        return False, "", f"PDF dependency missing (reportlab): {type(exc).__name__}. Install requirements."

    rec_id = record.get("id", "result")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = _safe_filename(f"deepfake_report_{rec_id}_{ts}.pdf")
    out_path = reports_dir / filename

    try:
        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
            title="Deepfake Detection Report",
        )
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="Muted", parent=styles["Normal"], textColor=colors.HexColor("#5B6780"), fontSize=9, leading=12))
        styles.add(ParagraphStyle(name="Section", parent=styles["Heading3"], fontSize=11, leading=14, spaceBefore=6, spaceAfter=4))

        label = str(record.get("label", "Unavailable"))
        confidence = record.get("confidence")
        conf_text = f"{float(confidence):.2f}%" if isinstance(confidence, (int, float)) else "Unavailable"

        story = []
        story.append(Paragraph("Deepfake Detection Report", styles["Title"]))
        story.append(Paragraph("AI-Powered Deepfake Detection System (FYP)", styles["Muted"]))
        story.append(Paragraph(
            "Note: This report is based on a model prediction. It is not confirmed forensic evidence. "
            "The classifier determines Real/Fake; Gemini (if used) only explains the result.",
            styles["Muted"],
        ))
        story.append(Spacer(1, 6 * mm))

        story.append(Paragraph("Detection Summary", styles["Section"]))
        summary_cell_style = ParagraphStyle(
            name="SummaryCell", parent=styles["Normal"], fontSize=9, leading=11
        )

        def _summary_value(value: Any) -> Any:
            # Paragraph cells wrap inside the column; long filenames would overflow plain strings.
            return Paragraph(_escape_xml(_fmt_meta_value(value, limit=300)), summary_cell_style)

        summary_rows = [
            ["Result ID", _summary_value(record.get("id", "N/A"))],
            ["Created At (UTC)", _summary_value(record.get("created_at", "N/A"))],
            ["Media Type", _summary_value(str(record.get("media_type", "N/A")).upper())],
            ["Filename", _summary_value(record.get("filename", "N/A"))],
            ["Classifier Label", _summary_value(label)],
            ["Confidence", _summary_value(conf_text)],
            ["Model", _summary_value(record.get("model_name", "N/A"))],
        ]
        table = Table(summary_rows, colWidths=[45 * mm, 120 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F9")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F1B33")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#FBFCFE")]),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDE3EC")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3EC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(table)
        story.append(Spacer(1, 4 * mm))

        if label == "Unavailable":
            story.append(Paragraph("Status Notice", styles["Section"]))
            story.append(
                Paragraph(
                    "Classifier result is <b>Unavailable</b>. No Real/Fake authenticity decision was made.",
                    styles["Normal"],
                )
            )
            story.append(Spacer(1, 2 * mm))

        story.append(Paragraph("System Note", styles["Section"]))
        story.append(Paragraph(_escape_xml(str(record.get("message") or "No additional notes.")), styles["Normal"]))

        explanation = record.get("explanation")
        if explanation:
            story.append(Spacer(1, 2 * mm))
            story.append(Paragraph("AI Explanation (Gemini)", styles["Section"]))
            story.append(Paragraph(_escape_xml(str(explanation)), styles["Normal"]))

        meta = record.get("meta") or {}
        if not isinstance(meta, dict):
            meta = {"value": meta}
        if meta:
            story.append(Spacer(1, 2 * mm))
            story.append(Paragraph("Technical Metadata", styles["Section"]))
            cell_style = ParagraphStyle(
                name="MetaCell", parent=styles["Normal"], fontSize=8, leading=10, wordWrap="CJK"
            )
            meta_rows = [["Key", "Value"]]
            for k, v in meta.items():
                # Paragraph cells wrap inside the column; plain strings would overflow the page.
                meta_rows.append(
                    [
                        Paragraph(_escape_xml(str(k)), cell_style),
                        Paragraph(_escape_xml(_fmt_meta_value(v)), cell_style),
                    ]
                )
            meta_table = Table(meta_rows, colWidths=[55 * mm, 110 * mm], repeatRows=1)
            meta_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F4F9")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDE3EC")),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDE3EC")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(meta_table)

        story.append(Spacer(1, 6 * mm))
        story.append(Paragraph(f"Generated: {datetime.now().isoformat(timespec='seconds')}", styles["Muted"]))
        doc.build(story)
        logger.info("PDF report generated: %s", filename)
        return True, str(out_path), None
    except Exception as exc:  # noqa: BLE001
        logger.exception("PDF generation failed for record %s", rec_id)
        return False, "", f"Failed to generate PDF: {sanitize_error(exc)}"


def delete_all_reports() -> int:
    """Delete generated PDF reports from the reports directory. Returns number deleted."""
    settings = get_settings()
    reports_dir = Path(settings.reports_dir)
    if not reports_dir.is_dir():
        return 0
    deleted = 0
    for path in reports_dir.glob("*.pdf"):
        if not path.is_file():
            continue
        try:
            path.unlink()
            deleted += 1
        except OSError:
            logger.warning("Could not delete report file %s", path.name)
    return deleted
