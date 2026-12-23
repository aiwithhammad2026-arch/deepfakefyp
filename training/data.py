"""Dataset for the folder layout  <root>/<split>/{real,fake}/*.jpg|png

Label convention matches the app:  real = 0, fake = 1.
NOTE: torchvision's ImageFolder sorts class names alphabetically (fake=0, real=1), which is the
OPPOSITE of this project. That is why a small custom dataset is used instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.preprocess import (
    IMAGE_EXTENSIONS,
    augment_rgb,
    crop_and_resize,
    normalize_chw,
    read_bgr,
)

CLASS_TO_LABEL = {"real": 0, "fake": 1}


class FaceFolder(Dataset):
    def __init__(self, root: str | Path, split: str, train: bool = False, use_face_crop: bool = False):
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split folder not found: {split_dir}")
        self.train = train
        self.use_face_crop = use_face_crop
        self.items: list[tuple[Path, int]] = []

        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            name = class_dir.name.lower()
            if name not in CLASS_TO_LABEL:
                raise ValueError(f"Unexpected folder '{class_dir.name}' in {split_dir}. Use only 'real' and 'fake'.")
            for f in sorted(class_dir.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                    self.items.append((f, CLASS_TO_LABEL[name]))

        if not self.items:
            raise ValueError(f"No images found under {split_dir} (expected {split_dir}/real and {split_dir}/fake).")

    def __len__(self) -> int:
        return len(self.items)

    def count_by_label(self) -> dict[int, int]:
        out = {0: 0, 1: 0}
        for _, label in self.items:
            out[label] += 1
        return out

    def __getitem__(self, index: int):
        # Skip unreadable files instead of crashing a long training run.
        for step in range(len(self.items)):
            path, label = self.items[(index + step) % len(self.items)]
            img = read_bgr(path)
            if img is None:
                continue
            rgb = crop_and_resize(img, self.use_face_crop)
            if self.train:
                rgb = augment_rgb(rgb, np.random.default_rng())
            return torch.from_numpy(normalize_chw(rgb)), torch.tensor(float(label), dtype=torch.float32)
        raise RuntimeError("No readable images in dataset.")
