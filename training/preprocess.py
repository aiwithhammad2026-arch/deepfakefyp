"""Preprocessing shared by training and evaluation.

It mirrors backend/detector.py exactly (OpenCV BGR->RGB, INTER_AREA resize to 224x224,
ImageNet mean/std) so the model is trained on the same kind of input it sees in the app.
No torch import here, so it can be tested anywhere.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.face import crop_primary_face

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_bgr(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR. np.fromfile + imdecode also works with non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def crop_and_resize(img_bgr: np.ndarray, use_face_crop: bool = False) -> np.ndarray:
    """Optional Haar face crop (same helper as the app), then 224x224 RGB uint8."""
    target = img_bgr
    if use_face_crop:
        face = crop_primary_face(img_bgr)
        if face is not None:
            target = face
    rgb = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def augment_rgb(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light training-time augmentation: flip, brightness/contrast, random JPEG re-compression.

    JPEG re-compression matters: real uploads are usually re-compressed by social media.
    """
    out = img_rgb
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.5:
        alpha = rng.uniform(0.85, 1.15)  # contrast
        beta = rng.uniform(-15, 15)  # brightness
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        quality = int(rng.integers(40, 96))
        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(out[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(out)


def normalize_chw(img_rgb: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 3xHxW, ImageNet-normalised."""
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1)).astype(np.float32)
