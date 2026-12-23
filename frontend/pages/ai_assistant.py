"""AI Assistant page - Gemini chat grounded in saved/session classifier results."""

from __future__ import annotations

import html

import streamlit as st

from backend.database import get_detection, list_detections
from backend.gemini_service import chat_about_result, get_gemini_status
from frontend.components.ui import badge, empty_state, error_state, loader, render_card, section_title
from frontend.state import get_last_result

SUGGESTED_PROMPTS = [
    "Explain my selected detection result in simple terms.",
    "What does confidence score mean in deepfake detection?",
    "Why can a video be hard to classify?",
    "What are common signs of deepfake media?",
    "What should I do if the result is Fake or Unavailable?",
]


def _resolve_context() -> tuple[dict | None, str | None]:
    """Build context options from session last_result and saved SQLite records."""
    last = get_last_result()
    records: list[dict] = []
    db_err: str | None = None
    try:
        records = list_detections(limit=30)
    except Exception as exc:  # noqa: BLE001
        db_err = f"Could not load saved records for context ({type(exc).__name__})."

    options: dict[str, tuple[str, int | None]] = {}
    if last:
        options["(Current session result)"] = ("session", None)
    for r in records:
        label = f"#{r['id']} | {str(r.get('media_type', '')).upper()} | {r.get('filename', '')} | {r.get('label', '')}" 
        options[label] = ("db", int(r["id"]))
    options["(General deepfake Q&A - no record)"] = ("none", None)

    choice = st.selectbox("Context record", list(options.keys()), key="assistant_context_choice")
    kind, rec_id = options[choice]
    if kind == "session":
        return last, db_err
    if kind == "db" and rec_id is not None:
        try:
            return get_detection(rec_id), db_err
        except Exception as exc:  # noqa: BLE001
            return None, f"Could not load record #{rec_id} ({type(exc).__name__})."
    return None, db_err


def render() -> None:
    status = get_gemini_status()
    configured = bool(status.get("configured"))

    left, right = st.columns([2, 1], gap="large")

    with right:
        section_title("Gemini Status", "Explanations only. API key is never shown.")
        if configured:
            render_card(
                body_html=(
                    f'<div class="kv-row"><span class="kv-key">Assistant</span><span class="kv-val">{badge("Configured", "real")}</span></div>'
                    f'<div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">{html.escape(str(status.get("model", "")))}</span></div>'
                ),
                compact=True,
            )
        else:
            render_card(
                body_html=(
                    f'<div class="kv-row"><span class="kv-key">Assistant</span><span class="kv-val">{badge("Unavailable", "warn")}</span></div>'
                    '<div class="kv-row"><span class="kv-key">API key</span><span class="kv-val">Not set</span></div>'
                ),
                compact=True,
            )
            st.warning(
                "Gemini AI Assistant is Unavailable because `GEMINI_API_KEY` is not configured in `.env` or environment variables.",
                icon=":material/warning:",
            )

        section_title("Context", "Select a saved or session detection result to ground the chat.")
        context, ctx_err = _resolve_context()
        if ctx_err:
            error_state("Context error", ctx_err)

        if context:
            label = str(context.get("label", "Unavailable"))
            conf = context.get("confidence")
            conf_text = f"{conf:.2f}%" if isinstance(conf, (int, float)) else "Unavailable"
            kind = "real" if label == "Real" else "fake" if label == "Fake" else "warn"
            ctx_html = (
                f'<div class="kv-row"><span class="kv-key">Verdict</span><span class="kv-val">{badge(label, kind)}</span></div>'
                f'<div class="kv-row"><span class="kv-key">Confidence</span><span class="kv-val">{html.escape(conf_text)}</span></div>'
                f'<div class="kv-row"><span class="kv-key">Media type</span><span class="kv-val">{html.escape(str(context.get("media_type", "N/A")).upper())}</span></div>'
                f'<div class="kv-row"><span class="kv-key">File</span><span class="kv-val">{html.escape(str(context.get("filename", "N/A")))}</span></div>'
            )
            render_card(body_html=ctx_html, compact=True)
            if label == "Unavailable":
                st.info(
                    "This detection result is Unavailable. The assistant will explain what Unavailable means and will not guess authenticity.",
                    icon=":material/info:",
                )
        else:
            render_card(
                body_html='<div class="muted">No detection result selected. You can ask general deepfake technology questions.</div>',
                compact=True,
            )

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        section_title("Suggested questions", "Click to send a question.")
        for idx, prompt in enumerate(SUGGESTED_PROMPTS):
            if st.button(prompt, key=f"suggest_{idx}", width="stretch", disabled=not configured):
                st.session_state["_pending_prompt"] = prompt
                st.rerun()

        st.markdown('<div class="dd-spacer"></div>', unsafe_allow_html=True)
        if st.button("Clear chat", width="stretch", disabled=not st.session_state.get("chat_messages")):
            st.session_state["chat_messages"] = []
            st.rerun()

        st.caption("Notice: Gemini only explains classifier results and deepfake concepts. Predictions are not confirmed forensic evidence.")

    with left:
        section_title("Chat", "Ask about saved detection results or deepfake technology.")

        messages = st.session_state.get("chat_messages", [])
        if not messages:
            if configured:
                empty_state(
                    "No messages yet",
                    "Ask a question below or pick a suggested prompt. Gemini is grounded in the selected classifier result.",
                )
            else:
                empty_state(
                    "AI Assistant Unavailable",
                    "Set GEMINI_API_KEY in your .env file to enable chat explanations. Classifier predictions and history work without Gemini.",
                )

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            with st.chat_message("user" if role == "user" else "assistant"):
                st.markdown(content)

        pending = st.session_state.pop("_pending_prompt", None)
        user_input = st.chat_input("Ask a question...", disabled=not configured)
        prompt = pending or user_input

        if prompt:
            messages = list(st.session_state.get("chat_messages", []))
            messages.append({"role": "user", "content": prompt})
            st.session_state["chat_messages"] = messages

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with loader("Waiting for Gemini response..."):
                    resp = chat_about_result(messages, context=context)
                if resp.get("ok"):
                    answer = resp["text"]
                    st.markdown(answer)
                    messages.append({"role": "assistant", "content": answer})
                    st.session_state["chat_messages"] = messages
                else:
                    err = resp.get("error") or "Unable to get a response from Gemini."
                    # Keep the user's message so it is not silently lost; the user can retry.
                    st.session_state["chat_messages"] = messages
                    error_state("Gemini request failed", str(err))

            if pending and resp.get("ok"):
                st.rerun()
