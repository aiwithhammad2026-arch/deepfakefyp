"""Model loading and prediction wrapper for EfficientNet-B0 (PyTorch).

IMPORTANT: This module must not fake predictions. If the model weights file is
missing or loading fails, it returns an honest Unavailable status with the real
reason. The classifier (not Gemini) decides Real/Fake.
"""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import MAX_IMAGE_MB, MAX_IMAGE_PIXELS, PROJECT_ROOT, display_path, sanitize_error
from backend.face import detect_primary_face
from backend.security import ANALYSIS_LIMITER

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FAKE_THRESHOLD = 0.5
MIN_VIDEO_FRAMES = 2
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024
AGGREGATION_METHOD_DOC = (
    "Evenly spaced frame sampling; EfficientNet-B0 P(fake) is computed for each sampled frame; "
    f"the video verdict uses the mean P(fake) across sampled frames (Fake if mean >= {FAKE_THRESHOLD}, "
    f"otherwise Real). At least {MIN_VIDEO_FRAMES} valid frames are required. "
    "The fake-frame ratio is reported as supporting evidence, not as a separate verdict rule."
)

_MODEL_CACHE: dict[str, Any] = {
    "key": None,
    "model": None,
    "device": None,
}


@dataclass
class PredictionResult:
    label: str  # "Real" | "Fake" | "Unavailable"
    confidence: float | None  # 0-100
    score_fake: float | None  # 0-1 raw P(fake) if available
    model_name: str
    message: str
    meta: dict[str, Any]


def _filename_only(filename: str) -> str:
    """Display/store only the base filename (never a host path)."""
    return Path(str(filename).replace("\\", "/")).name or "unknown"


def _sanitize_error(exc: Exception) -> str:
    """Return a short error description without absolute host/project paths."""
    return sanitize_error(exc)


def _resolve_model_path() -> Path:
    """Resolve weights path: MODEL_PATH env override or models/best_model.pth."""
    env_path = os.getenv("MODEL_PATH", "").strip()
    if env_path:
        path = Path(env_path).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path
    return DEFAULT_MODEL_PATH


def _expected_weights_sha256(path: Path) -> str | None:
    """Read optional '<weights>.sha256' manifest (hex digest as first token)."""
    manifest = path.parent / (path.name + ".sha256")
    if not manifest.is_file():
        return None
    try:
        token = manifest.read_text(encoding="utf-8").strip().split()[0].lower()
    except (OSError, IndexError):
        return None
    if len(token) == 64 and all(c in "0123456789abcdef" for c in token):
        return token
    return None


def _check_torch_runtime() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        from models.model import DeepfakeDetector  # noqa: F401

        return True, "PyTorch runtime ready."
    except Exception as exc:  # noqa: BLE001
        logger.warning("PyTorch runtime check failed: %s", _sanitize_error(exc))
        return False, f"PyTorch runtime unavailable ({_sanitize_error(exc)})."


def get_model_status() -> dict[str, Any]:
    """Return model availability status without loading heavy weights."""
    path = _resolve_model_path()
    weights_present = path.is_file()
    weights_empty = False
    if weights_present:
        try:
            weights_empty = path.stat().st_size == 0
        except OSError:
            weights_present = False
    torch_ok, torch_msg = _check_torch_runtime()
    safe_path = display_path(path)

    if not torch_ok:
        available = False
        message = torch_msg
    elif not weights_present:
        available = False
        message = f"Model weights file not found at '{safe_path}'. Place best_model.pth in models/."
    elif weights_empty:
        available = False
        message = f"Model weights file at '{safe_path}' is empty (0 bytes). Replace it with trained weights."
    else:
        available = True
        message = f"Model weights found at '{safe_path}'."

    return {
        "available": available,
        "model_name": "EfficientNetB0",
        "path": safe_path,
        "weights_present": weights_present and not weights_empty,
        "weights_empty": weights_empty,
        "torch_available": torch_ok,
        "message": message,
    }


def load_model() -> tuple[object | None, str]:
    """Load the PyTorch DeepfakeDetector model from models/best_model.pth.

    Checkpoints are loaded with ``weights_only=True`` ONLY. If safe loading fails, the
    model is reported Unavailable; untrusted pickle data is never executed.

    Returns (model, message). Model is None when unavailable or loading fails.
    """
    status = get_model_status()
    if not status["available"]:
        return None, status["message"]

    path = _resolve_model_path()
    safe_path = display_path(path)
    try:
        stat = path.stat()
        cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        return None, f"Cannot access model weights at '{safe_path}': {_sanitize_error(exc)}."

    if _MODEL_CACHE["key"] == cache_key and _MODEL_CACHE["model"] is not None:
        return _MODEL_CACHE["model"], "Model loaded (cached)."

    expected_sha = _expected_weights_sha256(path)
    if expected_sha is not None:
        try:
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            return None, f"Cannot read model weights at '{safe_path}' ({_sanitize_error(exc)})."
        if actual_sha != expected_sha:
            logger.error("Model weights checksum mismatch for %s", safe_path)
            return None, (
                f"Model weights checksum mismatch for '{path.name}'. "
                "Refusing to load a modified checkpoint."
            )

    try:
        import torch
        from models.model import DeepfakeDetector, get_device

        device = get_device()
        try:
            ckpt = torch.load(str(path), map_location=device, weights_only=True)
        except Exception as exc:  # noqa: BLE001
            # Never fall back to weights_only=False: that can execute arbitrary pickle code.
            logger.exception("Safe checkpoint load failed for %s", safe_path)
            return None, (
                f"Failed to load model weights safely from '{safe_path}' ({_sanitize_error(exc)}). "
                "Only weights_only=True checkpoints are accepted."
            )

        if not isinstance(ckpt, dict) or "model_state" not in ckpt or not isinstance(ckpt["model_state"], dict):
            return None, (
                f"Invalid checkpoint format in '{path.name}': expected dictionary with a 'model_state' dict."
            )
        if ckpt.get("arch") not in (None, "efficientnet_b0"):
            return None, f"Unsupported model architecture in '{path.name}': {ckpt.get('arch')!r}."
        if ckpt.get("image_size") not in (None, INPUT_SIZE):
            return None, f"Unsupported input size in '{path.name}': {ckpt.get('image_size')!r} (expected {INPUT_SIZE})."

        model = DeepfakeDetector(pretrained=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.to(device).eval()

        _MODEL_CACHE["key"] = cache_key
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["device"] = device
        logger.info("Loaded model weights from %s on %s", safe_path, device)
        return model, f"Model loaded from '{path.name}' on {device}."
    except Exception as exc:  # noqa: BLE001
        logger.exception("Model loading failed for %s", safe_path)
        return None, f"Failed to load model weights from '{safe_path}' ({_sanitize_error(exc)})."


def _decode_bgr(image_bytes: bytes) -> tuple[np.ndarray | None, str | None]:
    """Validate and decode image bytes with size, pixel-count and integrity checks."""
    if not image_bytes:
        return None, "Uploaded image is empty (0 bytes)."
    if len(image_bytes) > MAX_IMAGE_BYTES:
        size_mb = len(image_bytes) / (1024 * 1024)
        return None, f"Image is too large ({size_mb:.1f} MB). Maximum supported size is {MAX_IMAGE_MB} MB."

    try:
        from PIL import Image, UnidentifiedImageError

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

    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        return None, f"OpenCV unavailable for image preprocessing ({type(exc).__name__})."

    try:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Image decode failed: %s", _sanitize_error(exc))
        return None, "Could not decode image pixel data. The file may be corrupted."
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[0] <= 0 or img_bgr.shape[1] <= 0:
        return None, "Could not decode image. The file may be corrupted or an unsupported format."
    return img_bgr, None


def _preprocess_bgr(img_bgr: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    """Crop primary face (or fall back to full image) and normalize BGR array for EfficientNet-B0."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[0] <= 0 or img_bgr.shape[1] <= 0:
        return None, {}, "Invalid image array provided for preprocessing."

    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        return None, {}, f"OpenCV unavailable for image preprocessing ({type(exc).__name__})."

    orig_h, orig_w = img_bgr.shape[:2]
    face_crop, face_box, face_error = detect_primary_face(img_bgr)
    face_detected = face_crop is not None
    target_bgr = face_crop if face_crop is not None else img_bgr

    try:
        img_rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    except Exception as exc:  # noqa: BLE001
        return None, {}, f"Image preprocessing failed ({_sanitize_error(exc)})."

    tensor_np = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    tensor_np = (tensor_np - mean) / std
    tensor_np = np.transpose(tensor_np, (2, 0, 1))  # HWC -> CHW

    if face_detected:
        fallback_reason = None
    elif face_error is None:
        fallback_reason = "no_face"
    else:
        fallback_reason = "detector_unavailable"

    meta: dict[str, Any] = {
        "image_width": int(orig_w),
        "image_height": int(orig_h),
        "face_detected": face_detected,
        "face_detector_available": face_error is None,
        "fallback_used": not face_detected,
        "fallback_reason": fallback_reason,
        "input_size": INPUT_SIZE,
        "normalization": "imagenet",
    }
    if face_box is not None:
        meta["face_box"] = face_box
    if face_error:
        meta["face_detector_error"] = face_error
    return tensor_np, meta, None


def _preprocess_image(image_bytes: bytes) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    img_bgr, err = _decode_bgr(image_bytes)
    if err or img_bgr is None:
        return None, {}, err
    return _preprocess_bgr(img_bgr)


def _fallback_note(meta: dict[str, Any]) -> str:
    if meta.get("face_detected"):
        return "Primary face detected and analyzed."
    if meta.get("fallback_reason") == "detector_unavailable":
        return "Face detector unavailable; full-image fallback was used (reliability may be lower)."
    return "No face detected; full-image fallback was used (reliability may be lower)."


def predict_image(image_bytes: bytes, filename: str = "image") -> PredictionResult:
    """Run EfficientNet-B0 image prediction.

    Returns Unavailable when the image cannot be decoded or weights/runtime are unavailable.
    """
    status = get_model_status()
    safe_name = _filename_only(filename)
    base_meta: dict[str, Any] = {
        "filename": safe_name,
        "size_bytes": len(image_bytes),
        "model_path": status["path"],
    }

    if not ANALYSIS_LIMITER.allow("analysis"):
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message="Rate limit reached (60 analyses per minute). Please wait a moment and try again.",
            meta={**base_meta, "rate_limited": True},
        )

    tensor_np, prep_meta, prep_err = _preprocess_image(image_bytes)
    meta = {**base_meta, **prep_meta}
    if prep_err or tensor_np is None:
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=prep_err or "Image preprocessing failed.",
            meta=meta,
        )

    model, load_msg = load_model()
    if model is None:
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=load_msg,
            meta=meta,
        )

    try:
        import torch

        device = _MODEL_CACHE["device"] or torch.device("cpu")
        batch = torch.from_numpy(tensor_np).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = model(batch)[0]
            score_fake = float(torch.sigmoid(logit).item())

        label = "Fake" if score_fake >= FAKE_THRESHOLD else "Real"
        confidence = (score_fake if label == "Fake" else (1.0 - score_fake)) * 100.0
        meta["threshold"] = FAKE_THRESHOLD
        return PredictionResult(
            label=label,
            confidence=round(confidence, 4),
            score_fake=round(score_fake, 6),
            model_name=status["model_name"],
            message=_fallback_note(meta),
            meta=meta,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Image inference failed")
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=f"Inference failed ({_sanitize_error(exc)}).",
            meta=meta,
        )


def predict_video_frames(frames: list[Any], filename: str = "video") -> PredictionResult:
    """Aggregate EfficientNet-B0 predictions across multiple sampled video frames.

    Accepts a list of BGR np.ndarray frames (preferred) or encoded image bytes.
    Never issues a verdict from a single frame. Returns Unavailable if weights are missing
    or fewer than MIN_VIDEO_FRAMES valid frames are available.

    Decision rule: the mean P(fake) across sampled frames decides the verdict
    (Fake if mean >= FAKE_THRESHOLD, otherwise Real). The fake-frame ratio is reported
    as supporting evidence only, so a "Fake" verdict can never be shown with confidence
    below 50%. Confidence is the probability of the chosen label.
    """
    if not isinstance(frames, (list, tuple)):
        try:
            frames = list(frames) if frames is not None else []
        except TypeError:
            frames = []
    status = get_model_status()
    safe_name = _filename_only(filename)
    meta: dict[str, Any] = {
        "filename": safe_name,
        "frames_received": len(frames),
        "model_path": status["path"],
        "aggregation_method": AGGREGATION_METHOD_DOC,
        "decision_rule": f"Fake if mean P(fake) >= {FAKE_THRESHOLD} else Real",
    }

    if len(frames) < MIN_VIDEO_FRAMES:
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=(
                f"Video authenticity requires at least {MIN_VIDEO_FRAMES} sampled frames "
                f"(received {len(frames)}). Single-frame verdicts are never used."
            ),
            meta=meta,
        )

    if not ANALYSIS_LIMITER.allow("analysis"):
        meta["rate_limited"] = True
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message="Rate limit reached (60 analyses per minute). Please wait a moment and try again.",
            meta=meta,
        )

    model, load_msg = load_model()
    if model is None:
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=load_msg,
            meta=meta,
        )

    tensors: list[np.ndarray] = []
    faces_detected = 0
    no_face_frames = 0
    detector_unavailable_frames = 0

    for item in frames:
        if isinstance(item, (bytes, bytearray)):
            t_np, f_meta, err = _preprocess_image(bytes(item))
        elif isinstance(item, np.ndarray):
            t_np, f_meta, err = _preprocess_bgr(item)
        else:
            continue

        if err or t_np is None:
            logger.warning("Skipping a video frame that could not be preprocessed: %s", err)
            continue
        tensors.append(t_np)
        if f_meta.get("face_detected"):
            faces_detected += 1
        elif not f_meta.get("face_detector_available", False):
            detector_unavailable_frames += 1
        else:
            no_face_frames += 1

    fallback_frames = no_face_frames + detector_unavailable_frames
    meta["frames_analyzed"] = len(tensors)
    meta["faces_detected_count"] = faces_detected
    meta["fallback_frames_count"] = fallback_frames
    meta["no_face_frames_count"] = no_face_frames
    meta["detector_unavailable_frames_count"] = detector_unavailable_frames
    meta["face_detector_available"] = detector_unavailable_frames == 0
    meta["fallback_used"] = fallback_frames > 0
    if detector_unavailable_frames and (no_face_frames or faces_detected):
        meta["fallback_reason"] = "mixed"
    elif detector_unavailable_frames:
        meta["fallback_reason"] = "detector_unavailable"
    elif no_face_frames:
        meta["fallback_reason"] = "no_face"
    else:
        meta["fallback_reason"] = None

    if len(tensors) < MIN_VIDEO_FRAMES:
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=(
                f"Only {len(tensors)} valid frame(s) could be preprocessed; at least "
                f"{MIN_VIDEO_FRAMES} frames are required for aggregated video classification."
            ),
            meta=meta,
        )

    try:
        import torch

        device = _MODEL_CACHE["device"] or torch.device("cpu")
        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()

        frame_scores = [round(float(p), 6) for p in probs]
        mean_score = float(np.mean(frame_scores))
        fake_count = sum(1 for p in frame_scores if p >= FAKE_THRESHOLD)
        fake_ratio = fake_count / len(frame_scores)
        n_frames = len(frame_scores)

        label = "Fake" if mean_score >= FAKE_THRESHOLD else "Real"
        confidence = (mean_score if label == "Fake" else (1.0 - mean_score)) * 100.0

        meta.update(
            {
                "threshold": FAKE_THRESHOLD,
                "mean_score_fake": round(mean_score, 6),
                "fake_frame_count": fake_count,
                "fake_frame_ratio": round(fake_ratio, 4),
                "frame_scores": frame_scores,
            }
        )
        note = (
            f"Aggregated across {n_frames} sampled frames "
            f"(mean P(fake)={mean_score:.3f}, fake frames={fake_count}/{n_frames}). "
        )
        if detector_unavailable_frames:
            note += (
                f"Face detector unavailable for {detector_unavailable_frames}/{n_frames} frame(s); "
                "full-image fallback was used there (lower reliability). "
            )
        elif faces_detected == n_frames:
            note += f"Faces detected in {faces_detected}/{n_frames} sampled frames."
        else:
            note += (
                f"Faces detected in {faces_detected}/{n_frames} sampled frames; "
                f"{no_face_frames} frame(s) had no detected face and used full-image fallback "
                "(lower reliability for those frames)."
            )

        return PredictionResult(
            label=label,
            confidence=round(confidence, 4),
            score_fake=round(mean_score, 6),
            model_name=status["model_name"],
            message=note.strip(),
            meta=meta,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Video inference failed")
        return PredictionResult(
            label="Unavailable",
            confidence=None,
            score_fake=None,
            model_name=status["model_name"],
            message=f"Video inference failed ({_sanitize_error(exc)}).",
            meta=meta,
        )
