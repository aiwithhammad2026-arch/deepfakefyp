"""Video validation, single-pass metadata extraction, and frame sampling helpers.

No single-frame verdicts. Aggregation is handled in backend/detector.py and documented.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import MAX_VIDEO_MB

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - handled at runtime
    cv2 = None  # type: ignore

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_MAX_VIDEO_MB = MAX_VIDEO_MB
MAX_VIDEO_SAMPLE_FRAMES = 24


def validate_video_bytes(
    video_bytes: bytes,
    filename: str = "video.mp4",
    max_mb: int = DEFAULT_MAX_VIDEO_MB,
) -> str | None:
    """Validate uploaded video extension, non-empty payload, and size limit. Returns error or None."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_VIDEO_EXTENSIONS))
        return f"Unsupported video format '{ext or 'none'}'. Allowed formats: {allowed}."
    if not video_bytes:
        return "Uploaded video file is empty (0 bytes)."
    size_mb = len(video_bytes) / (1024 * 1024)
    if size_mb > max_mb:
        return f"Video is too large ({size_mb:.1f} MB). Maximum supported size is {max_mb} MB."
    return None


def _empty_meta(filename: str, size_bytes: int, error: str | None) -> dict[str, Any]:
    return {
        "filename": filename,
        "size_bytes": size_bytes,
        "duration_seconds": None,
        "fps": None,
        "frame_count": None,
        "width": None,
        "height": None,
        "error": error,
    }


def _extract_metadata(cap: Any, filename: str, size_bytes: int) -> dict[str, Any]:
    """Read basic metadata from an opened cv2.VideoCapture."""
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = (frame_count / fps) if fps > 0 and frame_count > 0 else None
    return {
        "filename": filename,
        "size_bytes": size_bytes,
        "duration_seconds": duration,
        "fps": fps if fps > 0 else None,
        "frame_count": frame_count if frame_count > 0 else None,
        "width": width if width > 0 else None,
        "height": height if height > 0 else None,
        "error": None,
    }


def read_video_metadata(video_bytes: bytes, filename: str = "video.mp4") -> dict[str, Any]:
    """Extract basic video metadata using OpenCV."""
    if cv2 is None:
        return _empty_meta(
            filename,
            len(video_bytes),
            "OpenCV is not installed. Install opencv-python-headless to process videos.",
        )

    val_err = validate_video_bytes(video_bytes, filename=filename)
    if val_err:
        return _empty_meta(filename, len(video_bytes), val_err)

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix or ".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    cap = cv2.VideoCapture(str(tmp_path))
    try:
        if not cap.isOpened():
            return _empty_meta(
                filename,
                len(video_bytes),
                "Could not open video file. Format may be unsupported or file is corrupted.",
            )
        return _extract_metadata(cap, filename, len(video_bytes))
    finally:
        cap.release()
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def sample_frames(video_bytes: bytes, filename: str = "video.mp4", max_frames: int = 12) -> dict[str, Any]:
    """Extract metadata and sample evenly spaced frames in a single OpenCV pass.

    Returns dict: {frames: list[np.ndarray BGR], indices: list[int], meta: dict, error: str|None}
    """
    if cv2 is None:
        meta = _empty_meta(
            filename,
            len(video_bytes),
            "OpenCV is not installed. Install opencv-python-headless to process videos.",
        )
        return {"frames": [], "indices": [], "meta": meta, "error": meta["error"]}

    val_err = validate_video_bytes(video_bytes, filename=filename)
    if val_err:
        meta = _empty_meta(filename, len(video_bytes), val_err)
        return {"frames": [], "indices": [], "meta": meta, "error": val_err}

    target_count = max(1, min(int(max_frames), MAX_VIDEO_SAMPLE_FRAMES))

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix or ".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    cap = cv2.VideoCapture(str(tmp_path))
    frames: list[np.ndarray] = []
    indices: list[int] = []
    try:
        if not cap.isOpened():
            err = "Could not open video file. Format may be unsupported or file is corrupted."
            return {"frames": [], "indices": [], "meta": _empty_meta(filename, len(video_bytes), err), "error": err}

        meta = _extract_metadata(cap, filename, len(video_bytes))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if total <= 0:
            count = 0
            while len(frames) < target_count:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append(frame)
                indices.append(count)
                count += 1
            if not frames:
                err = "No frames could be decoded from this video. The file may be corrupted."
                meta["error"] = err
                return {"frames": [], "indices": [], "meta": meta, "error": err}
            meta["frame_count"] = meta["frame_count"] or count
            return {"frames": frames, "indices": indices, "meta": meta, "error": None}

        sample_count = min(target_count, total)
        positions = np.linspace(0, total - 1, num=sample_count, dtype=int).tolist()
        seen: set[int] = set()
        for pos in positions:
            if pos in seen:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
            ok, frame = cap.read()
            actual_pos = int(pos)
            # Some VFR .mov/.mp4 containers fail to decode the exact final frame index
            if (not ok or frame is None) and pos >= total - 2 and total >= 3:
                fallback_pos = max(0, total - 3)
                if fallback_pos not in seen:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fallback_pos)
                    ok, frame = cap.read()
                    actual_pos = fallback_pos
            if not ok or frame is None:
                continue
            seen.add(actual_pos)
            frames.append(frame)
            indices.append(actual_pos)

        # Sequential fallback if random seeking failed on VFR containers
        if not frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            step = max(1, total // sample_count)
            idx = 0
            while len(frames) < sample_count:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    frames.append(frame)
                    indices.append(idx)
                idx += 1

        if not frames:
            err = "Frames could not be sampled from this video. Codec may be unsupported or file is corrupted."
            meta["error"] = err
            return {"frames": [], "indices": [], "meta": meta, "error": err}

        return {"frames": frames, "indices": indices, "meta": meta, "error": None}
    finally:
        cap.release()
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def bgr_to_rgb(frame_bgr: "np.ndarray") -> "np.ndarray":
    if cv2 is None:
        return frame_bgr[..., ::-1].copy()
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
