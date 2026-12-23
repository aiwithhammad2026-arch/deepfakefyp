"""Image Detection page - validate upload, detect face with fallback, predict, explain, save."""

from __future__ import annotations

from datetime import datetime, timezone
import html
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

from backend.config import MAX_IMAGE_MB, MAX_IMAGE_PIXELS, sanitize_error
from backend.database import insert_detection, update_explanation
from backend.detector import get_model_status, predict_image
from backend.face import detect_primary_face, get_face_detector_status
from backend.gemini_service import generate_explanation, get_gemini_status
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

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024


def _validate_and_decode_image(image_bytes: bytes, filename: str) -> tuple[np.ndarray | None, str | None]:
    """Validate file extension, byte size, pixel count, PIL integrity, and OpenCV decode."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, f"Unsupported file extension '{ext or 'none'}'. Allowed types: JPG, JPEG, PNG."

    if not image_bytes:
        return None, "The uploaded file is empty (0 bytes)."

    if len(image_bytes) > MAX_IMAGE_BYTES:
        size_mb = len(image_bytes) / (1024 * 1024)
        return None, f"Image is too large ({size_mb:.1f} MB). Maximum supported size is {MAX_IMAGE_MB} MB."

    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            width, height = pil_img.size
            if width <= 0 or height <= 0:
                return None, "Image has invalid dimensions."
            if width * height > MAX_IMAGE_PIXELS:
                return None, (
                    f"Image resolution is too large ({width}x{height}); maximum supported is "
                    f"{MAX_IMAGE_PIXELS:,} pixels."
                )
            pil_img.verify()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return None, f"Corrupted or unreadable image file ({type(exc).__name__})."
    except Exception as exc:  # noqa: BLE001
        if "DecompressionBomb" in type(exc).__name__:
            return None, "Image resolution is too large (decompression bomb guard)."
        return None, f"Corrupted or unreadable image file ({type(exc).__name__})."

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[0] <= 0 or img_bgr.shape[1] <= 0:
        return None, "Could not decode image pixel data. The file may be corrupted."

    return img_bgr, None


def render() -> None:
    model_status = get_model_status()
    gemini_status = get_gemini_status()
    face_status = get_face_detector_status()

    if not model_status.get("available"):
        st.warning(
            f"Classifier model unavailable: {model_status.get('message', 'Weights missing.')} "
            "Uploads will still be validated and recorded honestly as Unavailable.",
            icon=":material/info:",
        )
    if not face_status.get("available"):
        st.warning(
            f"Face detector unavailable: {face_status.get('message', 'Face detection cannot run.')} "
            "Full-image fallback will be used; prediction reliability may be lower.",
            icon=":material/info:",
        )

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        section_title("Upload Image", f"Supported formats: JPG, JPEG, PNG (max {MAX_IMAGE_MB} MB). Classifier decides Real/Fake.")
        uploaded = st.file_uploader(
            "Choose an image file",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            help="Upload a clear face image for best results. Heavily compressed or face-occluded images reduce reliability.",
        )

        img_bgr: np.ndarray | None = None
        image_bytes = b""
        decode_error: str | None = None
        face_crop: np.ndarray | None = None
        face_error: str | None = None
        run = False

        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            size_kb = len(image_bytes) / 1024
            st.caption(f"File: {Path(uploaded.name).name} | Size: {size_kb:.1f} KB | MIME: {uploaded.type or 'unknown'}")

            img_bgr, decode_error = _validate_and_decode_image(image_bytes, uploaded.name)
            if decode_error or img_bgr is None:
                error_state("Invalid or corrupted image", decode_error or "Could not decode image.")
            else:
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption=f"Uploaded: {Path(uploaded.name).name}", width="stretch")

                face_crop, _, face_error = detect_primary_face(img_bgr)
                if face_error is not None:
                    st.caption("Face detection is unavailable; the full image will be classified.")
                elif face_crop is not None:
                    st.markdown("**Face preview (detected)**")
                    st.image(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB), width=180)
                    st.caption("Primary face detected and cropped for classifier preprocessing.")
                else:
                    st.info(
                        "No face detected by the face detector. Falling back to the full image for analysis; "
                        "prediction reliability may be lower.",
                        icon=":material/info:",
                    )

            run = st.button(
                "Analyze Image",
                type="primary",
                width="stretch",
                disabled=(img_bgr is None),
            )
        else:
            empty_state(
                "No image selected",
                "Upload a JPG, JPEG, or PNG image to preview face detection, run classification, and view an optional Gemini explanation.",
            )

    with right:
        section_title("Detection Result", "Classifier output and explanation. Predictions are not confirmed forensic evidence.")

        if run and uploaded is not None and img_bgr is not None:
            with loader("Running EfficientNetB0 classifier..."):
                pred = predict_image(image_bytes, filename=uploaded.name)

            record = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "media_type": "image",
                "filename": Path(uploaded.name).name,
                "label": pred.label,
                "confidence": pred.confidence,
                "score_fake": pred.score_fake,
                "model_name": pred.model_name,
                "message": pred.message,
                "explanation": None,
                "meta": {
                    **pred.meta,
                    "content_type": uploaded.type,
                    "face_preview_detected": face_crop is not None,
                    "face_preview_available": face_error is None,
                },
            }

            try:
                rec_id = insert_detection(record)
                record["id"] = rec_id
            except Exception as exc:  # noqa: BLE001
                record["id"] = None
                record["db_error"] = f"Could not save record to SQLite: {sanitize_error(exc)}"

            st.session_state["selected_result_id"] = record.get("id")
            set_last_result(record)

        last = get_last_result()
        if not last or last.get("media_type") != "image":
            empty_state(
                "No image analysis yet",
                "Upload a valid image and click Analyze Image to see the classification result and save it to SQLite.",
            )
            return

        _render_result(last, gemini_status)


def _render_result(record: dict, gemini_status: dict) -> None:
    label = str(record.get("label", "Unavailable"))
    conf = record.get("confidence")
    conf_text = f"{conf:.2f}%" if isinstance(conf, (int, float)) else "Unavailable"

    kind = "real" if label == "Real" else "fake" if label == "Fake" else "unknown"
    card_html = (
        '<div style="display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px;">'
        "  <div>"
        '    <div class="dd-card-title" style="margin-bottom:4px;">Classifier Result</div>'
        f'    <div class="muted">Classifier verdict: <strong>{html.escape(label)}</strong> (EfficientNetB0)</div>'
        "  </div>"
        f"  {badge(label, kind)}"
        "</div>"
        f'<div class="dd-metric-value" style="font-size:34px; margin-bottom:6px;">{html.escape(conf_text)}</div>'
        '<div class="muted">Confidence score</div>'
    )
    render_card(body_html=card_html)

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

    kv_block(
        [
            ("File", str(record.get("filename", "N/A"))),
            ("Verdict label", label),
            ("Confidence", conf_text),
            ("Face handling", face_mode),
            ("Model", str(record.get("model_name", "N/A"))),
            ("Record ID", str(record.get("id") if record.get("id") is not None else "Not saved")),
            ("Created (UTC)", str(record.get("created_at", "N/A")).replace("T", " ").replace("+00:00", " UTC")),
        ]
    )

    msg = record.get("message")
    if msg:
        if label == "Unavailable" or meta.get("fallback_used"):
            st.warning(msg, icon=":material/warning:")
        else:
            st.info(msg, icon=":material/info:")

    if record.get("db_error"):
        error_state("Database save failed", str(record["db_error"]))

    st.caption("Notice: This prediction is a probabilistic model output, not confirmed forensic evidence.")

    if record.get("id") is not None:
        if st.button("Open full Detection Results", width="stretch"):
            from frontend.navigation import get_page

            st.session_state["selected_result_id"] = record["id"]
            st.switch_page(get_page("Detection results"))

    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    section_title("AI Explanation (Gemini)", "Gemini explains the classifier output. It never decides Real/Fake.")

    if not gemini_status.get("configured"):
        render_card(
            body_html=(
                '<div class="kv-row"><span class="kv-key">Gemini explanation</span>'
                f'<span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
            ),
            compact=True,
        )
        st.caption("Gemini is Unavailable because GEMINI_API_KEY is not set. Classifier predictions work independently.")
    else:
        if st.button("Generate Explanation", width="stretch"):
            with loader("Generating Gemini explanation..."):
                resp = generate_explanation(record)
            if resp.get("ok"):
                record["explanation"] = resp["text"]
                if record.get("id") is not None:
                    try:
                        update_explanation(int(record["id"]), resp["text"])
                    except Exception as exc:  # noqa: BLE001
                        st.warning(f"Generated explanation, but could not save to database ({type(exc).__name__}).")
                set_last_result(record)
                st.success("Explanation generated.")
            else:
                error_state("Gemini explanation unavailable", str(resp.get("error") or "Unknown error."))

        if record.get("explanation"):
            with st.expander("Gemini Explanation", expanded=True):
                st.markdown(record["explanation"])


