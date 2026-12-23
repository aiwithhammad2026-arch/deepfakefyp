"""Central page registry for Streamlit's native navigation.

All page titles, icons, and URLs are defined here so the entrypoint and pages
can link to each other without duplicating route definitions.
"""

from __future__ import annotations

import streamlit as st

from frontend.pages import (
    about,
    ai_assistant,
    analysis_history,
    analytics,
    detection_results,
    image_detection,
    model_information,
    overview,
    reports,
    settings,
    video_detection,
)

PAGE_SPECS = [
    {
        "title": "Dashboard",
        "icon": ":material/dashboard:",
        "url_path": "overview",
        "render": overview.render,
        "help": "Real statistics, recent detection activity, and live component status.",
    },
    {
        "title": "Image Detection",
        "icon": ":material/image:",
        "url_path": "image-detection",
        "render": image_detection.render,
        "help": "Upload an image, run the classifier, and optionally generate a Gemini explanation.",
    },
    {
        "title": "Video Detection",
        "icon": ":material/movie:",
        "url_path": "video-detection",
        "render": video_detection.render,
        "help": "Inspect video metadata, sample frames, and run aggregated detection without single-frame verdicts.",
    },
    {
        "title": "Detection Results",
        "icon": ":material/fact_check:",
        "url_path": "detection-results",
        "render": detection_results.render,
        "help": "View the full detail of a result, generate explanations, and export a PDF report.",
    },
    {
        "title": "Analysis History",
        "icon": ":material/history:",
        "url_path": "analysis-history",
        "render": analysis_history.render,
        "help": "Search, filter, paginate, and manage detection records stored in SQLite.",
    },
    {
        "title": "Analytics",
        "icon": ":material/bar_chart:",
        "url_path": "analytics",
        "render": analytics.render,
        "help": "Charts based only on real stored detection records and real evaluation metrics files.",
    },
    {
        "title": "AI Assistant",
        "icon": ":material/smart_toy:",
        "url_path": "ai-assistant",
        "render": ai_assistant.render,
        "help": "Ask Gemini about results or deepfake concepts. Gemini explains; it does not decide authenticity.",
    },
    {
        "title": "Model Information",
        "icon": ":material/model_training:",
        "url_path": "model-information",
        "render": model_information.render,
        "help": "Model architecture, preprocessing notes, evaluation status, and responsible-use limitations.",
    },
    {
        "title": "Reports",
        "icon": ":material/description:",
        "url_path": "reports",
        "render": reports.render,
        "help": "Generate and download PDF reports from saved detection records.",
    },
    {
        "title": "Settings",
        "icon": ":material/settings:",
        "url_path": "settings",
        "render": settings.render,
        "help": "Configuration status, database information, and local data management.",
    },
    {
        "title": "About",
        "icon": ":material/info:",
        "url_path": "about",
        "render": about.render,
        "help": "Project objectives, architecture, workflow, stack, and ethical limitations.",
    },
]

PAGES: list[st.Page] = [
    st.Page(
        spec["render"],
        title=spec["title"],
        icon=spec["icon"],
        url_path=spec["url_path"],
        help=spec["help"],
    )
    for spec in PAGE_SPECS
]

PAGE_BY_TITLE: dict[str, st.Page] = {page.title: page for page in PAGES}
PAGE_ALIASES = {
    "Overview": "Dashboard",
    "Image detection": "Image Detection",
    "Video detection": "Video Detection",
    "Detection results": "Detection Results",
    "Analysis history": "Analysis History",
    "AI assistant": "AI Assistant",
    "Model information": "Model Information",
}


def get_page(title: str) -> st.Page:
    """Return a registered page by its title (supports legacy aliases)."""
    resolved = PAGE_ALIASES.get(title, title)
    try:
        return PAGE_BY_TITLE[resolved]
    except KeyError as exc:
        raise KeyError(f"Unknown page: {title}") from exc
