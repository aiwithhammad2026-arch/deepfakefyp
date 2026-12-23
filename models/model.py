"""
DeepGuard AI - Deepfake classifier model.

Architecture: EfficientNet-B0 (ImageNet-pretrained) with a single-logit head.
Convention: label 0 = REAL, label 1 = FAKE.  sigmoid(logit) = P(fake).

This file defines the architecture only. Weights are produced by
training/train.py and saved to models/best_model.pth.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    """Use CUDA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DeepfakeDetector(nn.Module):
    """EfficientNet-B0 backbone + binary head (one logit = fake score)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (B,). Use BCEWithLogitsLoss for training."""
        return self.backbone(x).squeeze(1)

    # ---- helpers -------------------------------------------------------
    @property
    def gradcam_layer(self) -> nn.Module:
        """Last convolutional block, used for Grad-CAM."""
        return self.backbone.features[-1]

    def freeze_backbone(self) -> None:
        """Stage 1 of fine-tuning: train only the new head."""
        for p in self.backbone.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Stage 2 of fine-tuning: train everything with a small LR."""
        for p in self.backbone.features.parameters():
            p.requires_grad = True

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """P(fake) for a batch of preprocessed face tensors, shape (B,)."""
        self.eval()
        return torch.sigmoid(self.forward(x))


def build_model(pretrained: bool = True, device: Optional[torch.device] = None) -> DeepfakeDetector:
    device = device or get_device()
    return DeepfakeDetector(pretrained=pretrained).to(device)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, model: nn.Module, optimizer=None, epoch: int = 0,
                    metrics: Optional[dict] = None) -> None:
    """Save a checkpoint that backend/detector.py can load with ``weights_only=True``.

    Only tensors, primitives, dicts and lists are stored (no custom pickle objects).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": int(epoch),
        "metrics": metrics or {},
        "arch": "efficientnet_b0",
        "image_size": IMAGE_SIZE,
    }, path)


def load_model_for_inference(path: str, device: Optional[torch.device] = None) -> DeepfakeDetector:
    """Load trained weights. Raises a clear error if the file is missing."""
    device = device or get_device()
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Trained weights not found at '{path}'. Run training/train.py first, "
            "or place your best_model.pth in the models/ folder."
        )
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"Invalid checkpoint format at '{path}' (expected a dict with 'model_state').")
    model = DeepfakeDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Grad-CAM explainability
# ---------------------------------------------------------------------------
class GradCAM:
    """Grad-CAM for the single-logit detector. Highlights regions pushing toward FAKE."""

    def __init__(self, model: DeepfakeDetector):
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        layer = model.gradcam_layer
        self._h1 = layer.register_forward_hook(self._save_activation)
        self._h2 = layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _m, _i, out):
        self.activations = out.detach()

    def _save_gradient(self, _m, _gi, grad_out):
        self.gradients = grad_out[0].detach()

    def remove(self) -> None:
        self._h1.remove()
        self._h2.remove()

    def __call__(self, x: torch.Tensor) -> Tuple[np.ndarray, float]:
        """
        x: preprocessed tensor (1, 3, H, W).
        Returns (heatmap in [0,1] of shape (H, W), fake probability).
        """
        self.model.eval()
        self.model.zero_grad()
        x = x.clone().requires_grad_(True)
        logit = self.model(x)[0]
        logit.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)      # (1, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, torch.sigmoid(logit).item()


def overlay_heatmap(face_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a Grad-CAM map onto a BGR face crop (uint8) for display."""
    import cv2
    cam_resized = cv2.resize(cam, (face_bgr.shape[1], face_bgr.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    return cv2.addWeighted(heat, alpha, face_bgr, 1 - alpha, 0)


# ---------------------------------------------------------------------------
# Smoke test:  python models/model.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dev = get_device()
    print(f"Device: {dev}")
    net = build_model(pretrained=False, device=dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Parameters: {n_params:,}")

    dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=dev)
    print("Logits shape:", tuple(net(dummy).shape))
    print("P(fake):", net.predict_proba(dummy).cpu().numpy())

    cam_engine = GradCAM(net)
    cam, p = cam_engine(dummy[:1])
    print("Grad-CAM shape:", cam.shape, "| P(fake):", round(p, 4))
    cam_engine.remove()

    save_checkpoint("models/_smoke_test.pth", net)
    load_model_for_inference("models/_smoke_test.pth", dev)
    os.remove("models/_smoke_test.pth")
    print("Model OK.")
