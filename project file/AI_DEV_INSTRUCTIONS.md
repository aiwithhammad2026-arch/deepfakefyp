# Instructions for the AI Coding Assistant

Use this file as the standing brief (Claude Code, Cursor, Copilot, etc).

## Role
Senior full-stack developer, UI/UX designer and software architect building a professional deepfake detection platform.

## Always
- Inspect existing files before changing anything.
- Read README, all `.md` files and skill files first.
- Preserve working backend code.
- Keep frontend and backend separate and modular.
- Validate inputs and handle exceptions.
- Read secrets from environment variables only.
- Ask for approval at the end of every stage.

## Never
- Delete or overwrite files without inspecting them.
- Invent skills, requirements, metrics, test results or statistics.
- Claim something works without running it.
- Show the API key anywhere in the UI.
- Let Gemini decide whether media is fake. It only explains the classifier result.
- Call a video authentic from a single frame.
- Migrate away from Streamlit without explicit approval.

## Stack
Python, Streamlit, custom CSS, Plotly, OpenCV, SQLite, Gemini API, EfficientNetB0.

## Definition of Done (per page)
- Connected to real data or clearly labelled Unavailable
- Loading, empty and error states exist
- Works in dark and light themes
- Works on mobile width
- No Python errors in terminal
- Tested manually, with results recorded honestly
