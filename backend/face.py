"""Face detection helpers.

Uses OpenCV's bundled Haar cascade (opencv-python-headless 4.x) for frontal-face detection.

Contract:
- ``detect_faces`` / ``crop_primary_face`` return no faces / None ONLY when the detector ran
  and found no face. If the detector cannot run (OpenCV missing, OpenCV 5.x, missing cascade),
  they raise ``FaceDetectorUnavailableError``. Callers that display results to users should use
  ``detect_primary_face`` so an unavailable detector is reported as such, not as "no face".
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import sanitize_error

logger = logging.getLogger(__name__)

MIN_FACE_SIZE = (40, 40)
FACE_CASCADE_NAME = "haarcascade_frontalface_default.xml"

_CASCADE: Any = None
_CASCADE_ERROR: str | None = None
_CASCADE_LOAD_ATTEMPTED = False


class FaceDetectorUnavailableError(RuntimeError):
    """The face detector itself cannot run (distinct from 'no face found')."""


def reset_face_detector_cache() -> None:
    """Reset cached detector state (used by tests)."""
    global _CASCADE, _CASCADE_ERROR, _CASCADE_LOAD_ATTEMPTED
    _CASCADE = None
    _CASCADE_ERROR = None
    _CASCADE_LOAD_ATTEMPTED = False


def _load_cascade() -> Any:
    global _CASCADE, _CASCADE_ERROR, _CASCADE_LOAD_ATTEMPTED
    if _CASCADE is not None:
        return _CASCADE
    if _CASCADE_LOAD_ATTEMPTED:
        raise FaceDetectorUnavailableError(_CASCADE_ERROR or "Face detector unavailable.")

    _CASCADE_LOAD_ATTEMPTED = True
    try:
        import cv2  # type: ignore

        if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
            raise AttributeError(
                "cv2.CascadeClassifier/cv2.data is missing (OpenCV 5.x removed them; "
                "install opencv-python-headless>=4.10,<5)"
            )
        cascade_path = Path(cv2.data.haarcascades) / FACE_CASCADE_NAME
        if not cascade_path.is_file():
            raise FileNotFoundError(f"{FACE_CASCADE_NAME} was not found in cv2.data.haarcascades")
        detector = cv2.CascadeClassifier(str(cascade_path))
        if detector.empty():
            raise RuntimeError(f"OpenCV could not load {FACE_CASCADE_NAME}")
    except FaceDetectorUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001
        _CASCADE_ERROR = f"Face detector unavailable ({sanitize_error(exc)})."
        logger.error("Face detector initialization failed: %s", _CASCADE_ERROR)
        raise FaceDetectorUnavailableError(_CASCADE_ERROR) from exc

    _CASCADE = detector
    _CASCADE_ERROR = None
    return _CASCADE


def get_face_detector_status() -> dict[str, Any]:
    """Return face detector availability without raising."""
    try:
        _load_cascade()
    except FaceDetectorUnavailableError as exc:
        return {"available": False, "message": str(exc)}
    return {
        "available": True,
        "message": "Face detector ready (OpenCV Haar cascade, frontal faces; 4.x runtime).",
    }


def get_opencv_version() -> str | None:
    """Return the installed OpenCV version string, or None if unavailable."""
    try:
        import cv2  # type: ignore

        return str(getattr(cv2, "__version__", "") or None)
    except Exception:  # noqa: BLE001
        return None


def detect_faces(image_bgr: "np.ndarray") -> list[dict[str, Any]]:
    """Detect frontal faces and return bounding boxes.

    Returns an empty list only when the detector ran and found no face.
    Raises FaceDetectorUnavailableError when the detector cannot run.
    """
    if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0 or image_bgr.ndim not in (2, 3):
        raise ValueError("image_bgr must be a non-empty 2D/3D numpy array")

    detector = _load_cascade()
    import cv2  # type: ignore

    try:
        if image_bgr.ndim == 2:
            gray = image_bgr
        elif image_bgr.shape[2] == 4:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2GRAY)
        elif image_bgr.shape[2] == 3:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {image_bgr.shape[2]}")

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=MIN_FACE_SIZE,
        )
    except Exception as exc:  # noqa: BLE001
        raise FaceDetectorUnavailableError(f"Face detection failed ({sanitize_error(exc)}).") from exc

    return [
        {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        for (x, y, w, h) in faces
    ]


def _crop_face(image_bgr: "np.ndarray", face: dict[str, Any], padding: float) -> "np.ndarray | None":
    h_img, w_img = image_bgr.shape[:2]
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def crop_primary_face(image_bgr: "np.ndarray", padding: float = 0.2) -> "np.ndarray | None":
    """Return the largest face region (BGR) or None when no face is found.

    Raises FaceDetectorUnavailableError when the detector itself cannot run.
    """
    faces = detect_faces(image_bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: f["w"] * f["h"])
    return _crop_face(image_bgr, face, padding)


def detect_primary_face(
    image_bgr: "np.ndarray", padding: float = 0.2
) -> tuple["np.ndarray | None", dict[str, Any] | None, str | None]:
    """Safe wrapper for UI/inference.

    Returns ``(crop_or_none, selected_face_or_none, detector_error_or_none)``.
    ``detector_error`` is non-None only when the detector could not run; in that case
    ``crop`` is None and callers should say "detector unavailable", not "no face".
    """
    try:
        faces = detect_faces(image_bgr)
    except FaceDetectorUnavailableError as exc:
        return None, None, str(exc)

    if not faces:
        return None, None, None

    face = max(faces, key=lambda f: f["w"] * f["h"])
    crop = _crop_face(image_bgr, face, padding)
    if crop is None:
        return None, face, "Detected face region was outside the image bounds."
    return crop, face, None
