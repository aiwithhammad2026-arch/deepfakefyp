"""Model Information page - verified architecture, preprocessing, evaluation status, and limitations."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from backend.config import DATA_DIR, MODELS_DIR, display_path, get_settings, sanitize_error
from backend.detector import (
    AGGREGATION_METHOD_DOC,
    FAKE_THRESHOLD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    get_model_status,
)
from backend.face import get_face_detector_status, get_opencv_version
from frontend.components.ui import badge, error_state, kv_block, loader, render_card, section_title


def _load_metrics_file() -> tuple[dict | None, str | None]:
    """Load real evaluation metrics JSON if present. Returns (data, error)."""
    settings = get_settings()
    candidates = [
        settings.model_path.parent / "metrics.json",
        MODELS_DIR / "metrics.json",
        DATA_DIR / "metrics.json",
    ]
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    return None, f"Evaluation file '{display_path(path)}' must contain a JSON object."
                return data, None
            except Exception as exc:  # noqa: BLE001
                return None, f"Could not parse evaluation file '{display_path(path)}' ({sanitize_error(exc)})."
    return None, None


def render() -> None:
    with loader("Checking model and evaluation status..."):
        model = get_model_status()
        settings = get_settings()
        face_status = get_face_detector_status()
        opencv_version = get_opencv_version()
        metrics, metrics_err = _load_metrics_file()

    top_l, top_r = st.columns([1.2, 1], gap="large")

    with top_l:
        section_title("Model Overview", "Classifier architecture defined in models/model.py.")
        status_label = "Available" if model.get("available") else "Unavailable"
        status_kind = "real" if model.get("available") else "warn"

        model_overview_html = (
            '<div style="display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:12px;">'
            "  <div>"
            '    <div class="dd-card-title" style="margin-bottom:4px;">DeepfakeDetector (EfficientNet-B0)</div>'
            '    <div class="muted">PyTorch binary CNN classifier - single-logit head</div>'
            "  </div>"
            f"  {badge(status_label, status_kind)}"
            "</div>"
            '<p style="color:var(--text-muted); font-size:14px; line-height:1.7; margin:0;">'
            "Backbone: <strong style='color:var(--text);'>torchvision.models.efficientnet_b0</strong> "
            "with custom classifier head "
            "(<code>Dropout(0.4) -> Linear(1280, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 1)</code>). "
            "<strong style='color:var(--text);'>Gemini does not make authenticity decisions</strong> - "
            "it only explains the classifier output."
            "</p>"
        )
        render_card(body_html=model_overview_html)

        section_title("Architecture & Preprocessing (from models/model.py)", "Exact parameters enforced by the inference pipeline.")
        kv_block(
            [
                ("Framework", "PyTorch (CPU runtime configured)"),
                ("Backbone", "EfficientNet-B0 (1280 backbone features)"),
                ("Classification head", "Linear(1280→256) + ReLU + Dropout + Linear(256→1)"),
                ("Input size", f"{INPUT_SIZE} x {INPUT_SIZE} RGB"),
                (
                    "Face handling",
                    "OpenCV Haar cascade primary face crop; full-image fallback when no face is found "
                    "or the detector is unavailable (lower reliability)",
                ),
                ("Normalization mean", f"{IMAGENET_MEAN}"),
                ("Normalization std", f"{IMAGENET_STD}"),
                ("Output & labels", f"sigmoid(logit) = P(fake) | 0 = Real, 1 = Fake (threshold {FAKE_THRESHOLD})"),
                ("Checkpoint key", "ckpt['model_state'] loaded with torch weights_only=True (strict)"),
            ]
        )

        section_title("Video Aggregation Method", "How multi-frame video verdicts are computed.")
        st.info(AGGREGATION_METHOD_DOC, icon=":material/info:")

    with top_r:
        section_title("Model Status", "Local runtime and weights check.")
        kv_block(
            [
                ("Model name", str(model.get("model_name", "EfficientNetB0"))),
                ("Configured path", display_path(settings.model_path)),
                ("Weights found", "Yes" if model.get("weights_present") else "No"),
                ("PyTorch ready", "Yes" if model.get("torch_available") else "No"),
                ("OpenCV version", opencv_version or "Unavailable"),
                ("Face detector", "Ready" if face_status.get("available") else "Unavailable"),
                ("Status", status_label),
            ]
        )
        if not model.get("available"):
            st.warning(str(model.get("message") or "Model weights unavailable."), icon=":material/warning:")
        else:
            st.caption(str(model.get("message", "")))
        if not face_status.get("available"):
            st.warning(str(face_status.get("message") or "Face detector unavailable."), icon=":material/warning:")
        else:
            st.caption(str(face_status.get("message", "")))

        section_title("Evaluation Metrics", "Real evaluation metrics only (no invented numbers).")
        if metrics_err:
            error_state("Evaluation file error", metrics_err)
        elif not metrics:
            render_card(
                body_html=(
                    '<div class="kv-row"><span class="kv-key">Evaluation status</span>'
                    f'<span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
                ),
                compact=True,
            )
            kv_block(
                [
                    ("Accuracy", "Unavailable"),
                    ("Precision", "Unavailable"),
                    ("Recall", "Unavailable"),
                    ("F1 Score", "Unavailable"),
                    ("AUC", "Unavailable"),
                ]
            )
            st.caption("No metrics.json evaluation file found in models/ or data/. Real metrics will appear once evaluated with trained weights.")
        else:
            rows = []
            for key in ["accuracy", "precision", "recall", "f1", "f1_score", "auc"]:
                if key in metrics:
                    rows.append((key.replace("_", " ").upper(), str(metrics[key])))
            if rows:
                kv_block(rows)
            with st.expander("Raw metrics.json"):
                st.code(json.dumps(metrics, indent=2, ensure_ascii=False), language="json")

        section_title("Dataset", "Training dataset information.")
        dataset_info = metrics.get("dataset") if isinstance(metrics, dict) else None
        if isinstance(dataset_info, dict) and dataset_info:
            dataset_rows = [
                (str(k).replace("_", " ").title(), str(v))
                for k, v in dataset_info.items()
                if isinstance(v, (str, int, float, bool))
            ]
            if dataset_rows:
                kv_block(dataset_rows)
            else:
                st.caption("Dataset metadata in metrics.json has no scalar fields.")
        else:
            render_card(
                body_html=(
                    '<div class="kv-row"><span class="kv-key">Dataset metadata</span>'
                    f'<span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
                ),
                compact=True,
            )
            st.caption(
                "Dataset details are Unavailable because metrics.json contains no dataset metadata."
            )

    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    section_title("Limitations & Responsible Use", "Important context for interpreting results.")
    if model.get("available"):
        weights_li = (
            '<li><strong style="color:var(--text);">Model weights loaded.</strong> '
            '<code>models/best_model.pth</code> is present and loaded, but its accuracy depends on the '
            "training data and can drop on unseen generators, compression, or domains.</li>"
        )
    else:
        weights_li = (
            '<li><strong style="color:var(--text);">Weights unverified.</strong> Model predictions remain '
            "Unavailable until <code>models/best_model.pth</code> is supplied and verified.</li>"
        )
    limitations_html = (
        '<ul style="margin:0; padding-left: 18px; color: var(--text-muted); line-height:1.8; font-size:14px;">'
        '<li><strong style="color:var(--text);">Not forensic proof.</strong> Outputs are model probabilities and can be wrong.</li>'
        f"{weights_li}"
        '<li><strong style="color:var(--text);">Dataset/domain shift.</strong> Accuracy can degrade on unseen generators, lighting, or social-media recompression.</li>'
        '<li><strong style="color:var(--text);">Face detection fallback.</strong> When no frontal face is detected, full-image fallback reduces prediction reliability.</li>'
        '<li><strong style="color:var(--text);">Human review.</strong> Always verify high-stakes media via source provenance and qualified human experts.</li>'
        "</ul>"
    )
    render_card(body_html=limitations_html)
