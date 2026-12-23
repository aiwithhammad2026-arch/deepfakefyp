"""About page - project objectives, architecture, workflow, and honest limitations."""

from __future__ import annotations

import streamlit as st

from frontend.components.ui import kv_block, render_card, section_title


def render() -> None:
    left, right = st.columns([1.2, 1], gap="large")

    with left:
        section_title("About This Project", "AI-Powered Deepfake Detection System (Final Year Project).")
        overview_html = (
            '<p style="color:var(--text-muted); font-size:14px; line-height:1.8; margin:0;">'
            "This Final Year Project provides a transparent deepfake analysis workflow for images and videos. "
            'A PyTorch <strong style="color:var(--text);">EfficientNet-B0</strong> classifier produces the Real/Fake prediction '
            "and confidence score, while the optional <strong style='color:var(--text);'>Gemini API</strong> explains that output "
            "in plain language. Predictions are probabilistic model outputs - "
            '<strong style="color:var(--text);">not confirmed forensic proof</strong>.'
            "</p>"
        )
        render_card(body_html=overview_html)

        section_title("Objectives", "Core goals of the platform.")
        objectives_html = (
            '<ul style="margin:0; padding-left:18px; color:var(--text-muted); line-height:1.8; font-size:14px;">'
            "<li>Validate uploaded media (type, size, file integrity) before running classification.</li>"
            "<li>Crop primary faces automatically with a documented full-image fallback when no face is found.</li>"
            "<li>Present classifier verdicts (Real / Fake / Unavailable) with explicit text labels and confidence scores.</li>"
            "<li>Aggregate multiple sampled frames for video analysis rather than judging from a single frame.</li>"
            "<li>Persist every analysis attempt in local SQLite storage for search, filtering, and PDF reporting.</li>"
            "<li>Use Gemini strictly as an explainer grounded in classifier output, never as the authenticity judge.</li>"
            "</ul>"
        )
        render_card(body_html=objectives_html, compact=True)

        section_title("End-to-End Workflow", "How media flows through the system.")
        kv_block(
            [
                ("1. Upload & validate", "Verify file extension, size limit, and image/video decoding"),
                ("2. Face preprocessing", "Haar Cascade face crop; full-image fallback (lower reliability) if absent"),
                ("3. Classify", "EfficientNet-B0 (224x224 RGB, ImageNet norm) computes P(fake) = sigmoid(logit)"),
                ("4. Aggregate (video)", "Sample evenly spaced frames and aggregate scores (Stage 4)"),
                ("5. Store", "Save result, metadata, and fallback flag to SQLite"),
                ("6. Explain (optional)", "Gemini explains the classifier output if GEMINI_API_KEY is set"),
                ("7. Report", "Export a structured A4 PDF summary with disclaimers"),
            ]
        )

    with right:
        section_title("Architecture & Stack", "Modular separation of frontend, backend, and models.")
        kv_block(
            [
                ("Frontend", "Streamlit + custom CSS design tokens + Plotly"),
                ("Classifier", "PyTorch EfficientNet-B0 (models/model.py, weights at models/best_model.pth)"),
                ("Media & face", "OpenCV (Haar Cascade + frame sampling) & Pillow"),
                ("AI explanations", "Google Gemini API (explanations only; optional)"),
                ("Database", "Local SQLite (data/detections.db)"),
                ("PDF reports", "ReportLab"),
            ]
        )

        section_title("Honest Limitations", "Important technical and ethical boundaries.")
        limitations_html = (
            '<ul style="margin:0; padding-left:18px; color:var(--text-muted); line-height:1.8; font-size:14px;">'
            "<li>Predictions are probabilistic and cannot serve as standalone legal or forensic proof.</li>"
            "<li>Model predictions remain Unavailable until trained weights (<code>models/best_model.pth</code>) are provided and verified.</li>"
            "<li>Accuracy can drop on unseen manipulation techniques, heavy compression, low light, or occluded faces.</li>"
            "<li>Full-image fallback (when no frontal face is detected) reduces prediction reliability.</li>"
            "<li>Evaluation metrics (accuracy, precision, recall, F1, AUC) remain Unavailable without a real <code>metrics.json</code> file.</li>"
            "</ul>"
        )
        render_card(body_html=limitations_html, compact=True)

        section_title("Project Details", "Academic metadata.")
        kv_block(
            [
                ("Developer", "Hammad"),
                ("Project type", "Final Year Project"),
                ("University", "Not added yet"),
                ("Supervisor", "Not added yet"),
                ("Year", "Not added yet"),
            ]
        )

    st.markdown('<div class="dd-divider"></div>', unsafe_allow_html=True)
    st.caption("Deepfake Detection System - Built with Streamlit - Classifier decides; Gemini explains. Predictions are not forensic proof.")
