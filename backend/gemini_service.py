"""Gemini API service (google-genai SDK).

Gemini is used ONLY to explain the classifier's result. It must never decide
whether media is Real/Fake. API key is read from environment variables only.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.config import display_path, get_settings
from backend.security import GEMINI_LIMITER

logger = logging.getLogger(__name__)


def get_gemini_status() -> dict[str, Any]:
    settings = get_settings()
    return {
        "configured": settings.gemini_configured,
        "model": settings.gemini_model,
        "message": "Gemini API key configured." if settings.gemini_configured else "GEMINI_API_KEY not set.",
    }


def _build_explanation_prompt(result: dict[str, Any]) -> str:
    """Build a prompt that passes classifier output as input; Gemini explains only."""
    label = result.get("label", "Unavailable")
    confidence = result.get("confidence")
    media_type = result.get("media_type", "media")
    filename = result.get("filename", "unknown")
    notes = result.get("message", "")

    conf_text = f"{confidence:.1f}%" if isinstance(confidence, (int, float)) else "Unavailable"
    return f"""You are an assistant explaining an AI deepfake detection result to a non-expert user.

IMPORTANT RULES:
- The classifier has already made the decision. You MUST NOT decide or override whether the media is real or fake.
- Do not claim forensic certainty. This is a model prediction, not legal/forensic proof.
- Be clear, calm, and professional.
- If the result is Unavailable, explain what that means and what setup is needed.

Classifier output (input to you):
- Media type: {media_type}
- File: {filename}
- Classifier label: {label}
- Classifier confidence: {conf_text}
- System note: {notes}

Please provide:
1. A short plain-language explanation of what this classifier result means.
2. What confidence means in this context (and its limits).
3. Practical next steps for the user (e.g., verify source, try higher-quality media, consult expert for high-stakes cases).
4. A brief limitation reminder.

Keep the response concise and structured."""


def _friendly_gemini_error(exc: Exception) -> str:
    """Map Gemini SDK / network exceptions to safe, friendly messages (never exposes keys).

    Uses the HTTP status code / gRPC status first and whole-word matching second,
    so ordinary words such as "generate" or "moderate" are not mistaken for "rate".
    """
    err_name = type(exc).__name__
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    msg = str(getattr(exc, "message", None) or exc)
    low = f"{status} {msg}".lower()

    # Gemini reports a bad key as HTTP 400 "API key not valid", so test the text first.
    if (
        code in (401, 403)
        or status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
        or re.search(r"api[ _-]?key", low)
    ):
        return "Gemini API key is invalid or missing permissions. Check GEMINI_API_KEY."

    if (
        code == 429
        or status == "RESOURCE_EXHAUSTED"
        or re.search(r"\b(quota|rate[ _-]?limit|too many requests|429)\b", low)
    ):
        return "Gemini rate limit or quota reached. Please wait a moment and try again."

    if code == 404 or status == "NOT_FOUND" or re.search(r"\bmodel\b.*\bnot found\b|\bnot_found\b", low):
        return "Configured Gemini model was not found or is unsupported. Check GEMINI_MODEL."

    if isinstance(exc, (ConnectionError, TimeoutError)) or re.search(
        r"\b(timeout|timed out|connection|network|dns|unreachable|name or service not known)\b", low
    ):
        return "Network error while contacting Gemini. Check your internet connection and try again."

    if code in (500, 502, 503, 504) or status in {"UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"}:
        return "Gemini is temporarily unavailable or overloaded. Please try again shortly."

    if code == 400 or status == "INVALID_ARGUMENT":
        return "Gemini rejected the request (invalid argument). Check GEMINI_MODEL and try again."

    return f"Gemini request failed ({err_name}). Please try again."


def generate_explanation(result: dict[str, Any]) -> dict[str, Any]:
    """Generate an explanation for a classifier result.

    Returns dict with keys: ok (bool), text (str), error (str|None).
    """
    if not isinstance(result, dict):
        result = {}

    status = get_gemini_status()
    if not status["configured"]:
        return {
            "ok": False,
            "text": "",
            "error": "Gemini is not configured. Set GEMINI_API_KEY in your environment/.env file. The classifier result is still valid on its own.",
        }
    if not GEMINI_LIMITER.allow("gemini"):
        logger.info("Gemini explanation request blocked by local rate limiter")
        return {
            "ok": False,
            "text": "",
            "error": "Gemini rate limit reached for this app (10 requests per minute). Please wait a moment and try again.",
        }

    prompt = _build_explanation_prompt(result)

    try:
        from google import genai

        settings = get_settings()
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
        )
        text = getattr(response, "text", None) or ""
        if not text.strip():
            logger.warning("Gemini explanation returned an empty response")
            return {"ok": False, "text": "", "error": "Gemini returned an empty response. Please try again."}
        return {"ok": True, "text": text.strip(), "error": None}
    except Exception as exc:  # noqa: BLE001
        friendly = _friendly_gemini_error(exc)
        logger.warning("Gemini explanation request failed (%s): %s", type(exc).__name__, friendly)
        return {"ok": False, "text": "", "error": friendly}


def chat_about_result(messages: list[dict[str, str]], context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Chat response grounded in optional detection context.

    messages: list of {"role": "user"|"assistant", "content": "..."}
    """
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        return {"ok": False, "text": "", "error": "Please enter a message before sending."}
    last = str(messages[-1].get("content") or "").strip()
    if not last:
        return {"ok": False, "text": "", "error": "Please enter a message before sending."}

    status = get_gemini_status()
    if not status["configured"]:
        return {
            "ok": False,
            "text": "",
            "error": "Gemini is not configured. Set GEMINI_API_KEY to use the AI assistant.",
        }
    if not GEMINI_LIMITER.allow("gemini"):
        logger.info("Gemini chat request blocked by local rate limiter")
        return {
            "ok": False,
            "text": "",
            "error": "Gemini rate limit reached for this app (10 requests per minute). Please wait a moment and try again.",
        }

    context_block = "No detection result is currently loaded."
    if context:
        label = context.get("label", "Unavailable")
        conf = context.get("confidence")
        conf_text = f"{conf:.1f}%" if isinstance(conf, (int, float)) else "Unavailable"
        context_block = (
            f"Current classifier result context (do not override): "
            f"label={label}, confidence={conf_text}, media_type={context.get('media_type', 'unknown')}, "
            f"filename={context.get('filename', 'unknown')}. System note: {context.get('message', '')}"
        )

    system_instruction = (
        "You are a helpful assistant for a deepfake detection system. "
        "You explain results and deepfake concepts. "
        "You MUST NOT decide if media is real or fake; the classifier does that. "
        "If the classifier result is Unavailable (or no result is loaded), state clearly that the result is Unavailable and NEVER guess whether the media is real or fake. "
        "Be honest about uncertainty and limitations. "
        "If asked for forensic/legal certainty, clearly state this tool provides model predictions, not proof.\n\n"
        f"Context: {context_block}"
    )

    try:
        from google import genai
        from google.genai import types

        settings = get_settings()
        client = genai.Client(api_key=settings.gemini_api_key)

        history: list[types.Content] = []
        for m in messages[:-1]:
            if not isinstance(m, dict):
                continue
            role = "user" if m.get("role") == "user" else "model"
            content = str(m.get("content") or "").strip()
            if content:
                history.append(types.Content(role=role, parts=[types.Part.from_text(text=content)]))

        chat = client.chats.create(
            model=settings.gemini_model,
            config=types.GenerateContentConfig(system_instruction=system_instruction),
            history=history or None,
        )
        response = chat.send_message(last)
        text = getattr(response, "text", None) or ""
        if not text.strip():
            logger.warning("Gemini chat returned an empty response")
            return {"ok": False, "text": "", "error": "Gemini returned an empty response."}
        return {"ok": True, "text": text.strip(), "error": None}
    except Exception as exc:  # noqa: BLE001
        friendly = _friendly_gemini_error(exc)
        logger.warning("Gemini chat request failed (%s): %s", type(exc).__name__, friendly)
        return {"ok": False, "text": "", "error": friendly}
