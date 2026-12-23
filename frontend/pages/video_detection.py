"""Video Detection page - validate upload, sample frames, aggregate predictions, explain, save."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
from pathlib import Path

import streamlit as st

from backend.config import sanitize_error
from backend.database import insert_detection, update_explanation
from backend.detector import AGGREGATION_METHOD_DOC, get_model_status, predict_video_frames
from backend.face import get_face_detector_status
from backend.gemini_service import generate_explanation, get_gemini_status
from backend.video import DEFAULT_MAX_VIDEO_MB, bgr_to_rgb, sample_frames, validate_video_bytes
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


def _safe_upload_name(name: str, fallback: str = "video.mp4") -> str:
    """Base filename only, handling both Windows and POSIX separators."""
    return Path(str(name or "").replace("\\", "/")).name.strip() or fallback


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "Unavailable"
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _sample_cached(video_bytes: bytes, filename: str, max_frames: int, file_id: str | None = None) -> dict:
    """Cache sampled frames in session state to avoid re-decoding on every Streamlit rerun.

    Uses Streamlit's per-upload ``file_id`` (cheap). Hashing the whole file, as before, re-read the
    entire upload (up to the 25 MB limit) on every widget click and made the page feel frozen.
    """
    ident = file_id or hashlib.sha256(video_bytes).hexdigest()
    cache_key = (ident, filename, len(video_bytes), int(max_frames))
    cached = st.session_state.get("_video_sample_cache")
    if isinstance(cached, dict) and cached.get("key") == cache_key:
        return cached["result"]

    result = sample_frames(video_bytes, filename=filename, max_frames=max_frames)
    if not result.get("error"):
        st.session_state["_video_sample_cache"] = {"key": cache_key, "result": result}
    return result


def render() -> None:
    model_status = get_model_status()
    gemini_status = get_gemini_status()
    face_status = get_face_detector_status()

    if not model_status.get("available"):
        st.warning(
            f"Classifier model unavailable: {model_status.get('message', 'Weights missing.')} "
            "Videos will be decoded/sampled and recorded honestly as Unavailable.",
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
        section_title(
            "Upload Video",
            f"Supported containers: MP4, AVI, MOV, MKV, WEBM (max {DEFAULT_MAX_VIDEO_MB} MB, codec dependent).",
        )
        uploaded = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            accept_multiple_files=False,
            help="Videos are analyzed by sampling multiple evenly spaced frames. A single frame never decides the video.",
        )

        max_frames = st.slider(
            "Frames to sample",
            min_value=4,
            max_value=24,
            value=12,
            step=1,
            help="Evenly spaced frames are sampled across the video for multi-frame aggregation.",
        )

        frames: list = []
        indices: list[int] = []
        meta: dict = {}
        video_bytes = b""
        sampled_ok = False
        run = False

        if uploaded is None:
            empty_state(
                "No video selected",
                "Upload a video to inspect metadata, preview evenly sampled frames, and run multi-frame analysis.",
            )
        else:
            video_bytes = uploaded.getvalue()
            safe_upload_name = _safe_upload_name(uploaded.name)
            size_mb = len(video_bytes) / (1024 * 1024)
            st.caption(f"File: {safe_upload_name} | Size: {size_mb:.2f} MB | MIME: {uploaded.type or 'unknown'}")

            val_err = validate_video_bytes(video_bytes, filename=safe_upload_name, max_mb=DEFAULT_MAX_VIDEO_MB)
            if val_err:
                error_state("Invalid video upload", val_err)
            else:
                with loader("Decoding video metadata and sampling frames..."):
                    sampled = _sample_cached(video_bytes, safe_upload_name, max_frames, getattr(uploaded, "file_id", None))

                if sampled.get("error"):
                    error_state("Video decoding failed", str(sampled["error"]))
                else:
                    sampled_ok = True
                    frames = sampled["frames"]
                    indices = sampled["indices"]
                    meta = sampled["meta"]

                    kv_block(
                        [
                            ("Duration", _fmt_duration(meta.get("duration_seconds"))),
                            ("FPS", f"{meta['fps']:.2f}" if meta.get("fps") else "Unavailable"),
                            ("Total frames", str(meta.get("frame_count") or "Unavailable")),
                            (
                                "Resolution",
                                f"{meta['width']}x{meta['height']}"
                                if meta.get("width") and meta.get("height")
                                else "Unavailable",
                            ),
                        ]
                    )

                    st.markdown(f"**Sampled frames ({len(frames)})**")
                    st.caption("Evenly spaced frames shown for transparency. Classification aggregates across all sampled frames.")

                    cols_per_row = 4
                    for i in range(0, len(frames), cols_per_row):
                        cols = st.columns(cols_per_row)
                        for j, col in enumerate(cols):
                            idx = i + j
                            if idx >= len(frames):
                                continue
                            with col:
                                st.image(bgr_to_rgb(frames[idx]), caption=f"Frame {indices[idx]}", width="stretch")

            run = st.button("Analyze Video", type="primary", width="stretch", disabled=not sampled_ok)

    with right:
        section_title("Detection Result", "Aggregated video result. No single-frame verdicts.")

        if run and uploaded is not None and sampled_ok:
            safe_upload_name = _safe_upload_name(uploaded.name)
            with loader("Running multi-frame video classifier..."):
                pred = predict_video_frames(frames, filename=safe_upload_name)

            record = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "media_type": "video",
                "filename": safe_upload_name,
                "label": pred.label,
                "confidence": pred.confidence,
                "score_fake": pred.score_fake,
                "model_name": pred.model_name,
                "message": pred.message,
                "explanation": None,
                "meta": {
                    **pred.meta,
                    "content_type": uploaded.type,
                    "size_bytes": len(video_bytes),
                    "duration_seconds": meta.get("duration_seconds"),
                    "fps": meta.get("fps"),
                    "frame_count_total": meta.get("frame_count"),
                    "width": meta.get("width"),
                    "height": meta.get("height"),
                    "frames_sampled": len(frames),
                    "sampled_frame_indices": indices,
                    "aggregation_method": pred.meta.get("aggregation_method", AGGREGATION_METHOD_DOC),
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
        if not last or last.get("media_type") != "video":
            empty_state(
                "No video analysis yet",
                "Upload a valid video and click Analyze Video to run multi-frame aggregation and save the record.",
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
        '    <div class="dd-card-title" style="margin-bottom:4px;">Aggregated Video Result</div>'
        f'    <div class="muted">Verdict: <strong>{html.escape(label)}</strong> - No single-frame verdict</div>'
        "  </div>"
        f"  {badge(label, kind)}"
        "</div>"
        f'<div class="dd-metric-value" style="font-size:34px; margin-bottom:6px;">{html.escape(conf_text)}</div>'
        '<div class="muted">Overall confidence</div>'
    )
    render_card(body_html=card_html)

    meta = record.get("meta") or {}
    summary_rows = [
        ("File", str(record.get("filename", "N/A"))),
        ("Verdict label", label),
        ("Confidence", conf_text),
        ("Model", str(record.get("model_name", "N/A"))),
        ("Frames sampled", str(meta.get("frames_sampled", "N/A"))),
        ("Duration", _fmt_duration(meta.get("duration_seconds"))),
        ("Record ID", str(record.get("id") if record.get("id") is not None else "Not saved")),
    ]
    if "fake_frame_ratio" in meta:
        summary_rows.append(("Fake frame ratio", f"{meta['fake_frame_ratio'] * 100:.1f}% ({meta.get('fake_frame_count', 0)}/{meta.get('frames_analyzed', 0)})"))
    kv_block(summary_rows)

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
        if st.button("Open full Detection Results", width="stretch", key="video_open_results"):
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
        st.caption("Gemini is Unavailable because GEMINI_API_KEY is not set.")
    else:
        if st.button("Generate Explanation", width="stretch", key="video_explain"):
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

