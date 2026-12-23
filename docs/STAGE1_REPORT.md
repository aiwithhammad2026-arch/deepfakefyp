# Stage 1 Inspection Report — AI-Powered Deepfake Detection System

**Project Directory:** `D:\FyP Project`  
**Stage:** Stage 1 — Inspect and Report (No code files modified, moved, deleted, or created)  
**Inspection Date:** 2026-12-16  

---

## 1. Project Overview

This Final Year Project is a Streamlit-based deepfake detection platform designed to classify uploaded images and videos as **Real** or **Fake** using an **EfficientNetB0** classifier, store detection history in **SQLite**, visualize analytics with **Plotly**, generate **PDF** reports via **ReportLab**, and optionally explain classifier outputs using the **Gemini API** (strictly for plain-language explanation and Q&A — never to decide authenticity).

**Current Project State:**  
The codebase contains a complete, modular UI shell (11 Streamlit pages, sidebar, header, CSS design tokens, and session state helpers) and structured backend modules (`config.py`, `database.py`, `detector.py`, `face.py`, `video.py`, `gemini_service.py`, `reports.py`). However, the core **EfficientNetB0 classifier is currently a safe stub** (`Unavailable` because model weights are missing and `load_model()` / `predict_image()` / `predict_video_frames()` are not wired to a real ML framework), `.env` and `metrics.json` do not exist, and the Python dependencies in `requirements.txt` are not yet installed in the local Python environment.

### Resolution of `README.md` `TO VERIFY` Items

| `README.md` Item | `TO VERIFY` Claim | Verified Reality in Project Files |
|---|---|---|
| Model file path (line 14) | `EfficientNetB0 (model file path: TO VERIFY)` | `backend/config.py` (line 45) reads `MODEL_PATH` from env, defaulting to `models/efficientnetb0_deepfake.pt`. **Gap:** `D:\FyP Project\models\` is empty; no `.pt`, `.pth`, `.h5`, `.keras`, or `.onnx` weights file exists in the project. *(Note: An external script at `D:\deep Fake face detection\models\model.py` references `models/best_model.pth`, which also does not exist on disk.)* |
| Requirements file (line 57) | `pip install -r requirements.txt # TO VERIFY: file exists` | **Exists:** `D:\FyP Project\requirements.txt` (9 packages). Note: `torch`/`torchvision` or `tensorflow` are not listed in it. |
| Env example copy (line 60) | `cp .env.example .env # TO VERIFY: file exists` | **Exists:** `D:\FyP Project\.env.example`. **Gap:** `.env` itself does not exist yet. |
| Env variable name (lines 61, 71) | `GEMINI_API_KEY` (`TO VERIFY`) | **Verified:** Both `.env.example` (line 5) and `backend/config.py` (line 43) use `GEMINI_API_KEY`. `backend/config.py` also optionally reads `GEMINI_MODEL` (default `gemini-1.5-flash`) and `MODEL_PATH` (default `models/efficientnetb0_deepfake.pt`). |
| Entry file & run command (lines 64, 77) | `streamlit run app.py` (`TO VERIFY`) | **Verified:** `D:\FyP Project\app.py` is the real Streamlit entry point (`main()` called under `if __name__ == "__main__":`). |

---

## 2. Files and Folders

All files observed in `D:\FyP Project` (excluding `__pycache__` bytecode):

```text
D:\FyP Project\
├── .env.example                     # Env template defining GEMINI_API_KEY= (195 B)
├── .gitignore                       # Ignores .env, venv, data/*.db, data/reports/, models/*.pt|pth|onnx|h5|keras|pkl (457 B)
├── AI_DEV_INSTRUCTIONS.md           # Standing rules for AI development (1,342 B)
├── DESIGN_SYSTEM.md                 # Visual tokens, typography, spacing, breakpoints (1,685 B)
├── DEVELOPMENT_PLAN.md              # 6-stage development plan and checklists (2,900 B)
├── README.md                        # Project overview, pages, setup, proposed structure (4,581 B)
├── START_HERE.md                    # Handoff guide and working process (3,847 B)
├── app.py                           # Main Streamlit entry point & 11-page router (3,232 B)
├── requirements.txt                 # 9 Python dependencies (171 B)
├── project file.zip                 # Zip archive containing identical copies of the 4 core .md docs (5,816 B)
├── project file\                    # Extracted folder with identical copies of the 4 core .md docs
│   ├── AI_DEV_INSTRUCTIONS.md
│   ├── DESIGN_SYSTEM.md
│   ├── DEVELOPMENT_PLAN.md
│   └── README.md
├── backend\
│   ├── __init__.py                  # Empty package marker (0 B)
│   ├── config.py                    # Env loading (.env), Paths, Settings dataclass (1,711 B)
│   ├── database.py                  # SQLite CRUD & aggregate stats for `detections` table (6,594 B)
│   ├── detector.py                  # PredictionResult dataclass, model status, safe Unavailable stubs (3,867 B)
│   ├── face.py                      # OpenCV Haar Cascade face detector & largest-face cropper (1,702 B)
│   ├── gemini_service.py            # Gemini explanation & chat service using google-generativeai (7,172 B)
│   ├── reports.py                   # ReportLab A4 PDF report generator (6,117 B)
│   └── video.py                     # OpenCV video metadata reader & evenly spaced frame sampler (4,485 B)
├── frontend\
│   ├── __init__.py                  # Empty package marker (0 B)
│   ├── state.py                     # Streamlit session_state defaults & getters/setters (981 B)
│   ├── components\
│   │   ├── __init__.py              # Empty package marker (0 B)
│   │   ├── header.py                # Top header bar with page title, subtitle, live status pill (2,090 B)
│   │   ├── sidebar.py               # Sidebar branding, 11 navigation buttons, theme toggle (2,588 B)
│   │   └── ui.py                    # Reusable HTML/Streamlit helpers: badge, card, metric_tile, kv_block, states (3,093 B)
│   ├── pages\
│   │   ├── __init__.py              # Empty package marker (0 B)
│   │   ├── overview.py              # KPI tiles, recent 8 analyses, component status, quick actions (5,220 B)
│   │   ├── image_detection.py       # Image upload, face preview crop, predict stub, DB save, Gemini explain (6,662 B)
│   │   ├── video_detection.py       # Video upload (<=200MB), metadata, sampled frame grid, predict stub, Gemini explain (8,481 B)
│   │   ├── detection_results.py     # Detailed record view, Gemini explain, PDF export, raw metadata JSON (5,497 B)
│   │   ├── analysis_history.py      # Search, filters, 10-per-page pagination, view, delete with confirm (4,585 B)
│   │   ├── analytics.py             # Plotly charts from DB + optional metrics.json loader (7,224 B)
│   │   ├── ai_assistant.py          # Multi-turn Gemini chat grounded in session last_result (4,770 B)
│   │   ├── model_information.py     # EfficientNetB0 overview, pipeline notes, metrics.json check, limitations (6,734 B)
│   │   ├── reports.py               # Generate PDF from DB records & list/download PDFs in data/reports/ (4,982 B)
│   │   ├── settings.py              # Theme toggle, masked Gemini key status, model/DB info, clear history (4,799 B)
│   │   └── about.py                 # Project summary, objectives, workflow, stack, ethics, developer card (5,673 B)
│   └── styles\
│       ├── __init__.py              # Empty package marker (0 B)
│       └── theme.css                # Dark & light CSS variables and component styling (8,260 B)
├── data\                            # Empty directory (runtime target for detections.db & reports/)
└── models\                          # Empty directory (runtime target for model weights & metrics.json)
```

**Note on external related directory found on `D:\`:**  
`D:\deep Fake face detection\` exists outside `D:\FyP Project` and contains `models\model.py` (a PyTorch `EfficientNet-B0` + `GradCAM` implementation expecting `models/best_model.pth`) and a sample video `39d220af60d34c8c8388d9410ca08721.mov` (9.29 MB). No trained weight files exist there either.

---

## 3. Documentation and Skill Files

- **Markdown files in project:**
  - `README.md` — Architecture, 11 pages, core principles, setup scaffold (with `TO VERIFY` markers), proposed folder layout.
  - `DEVELOPMENT_PLAN.md` — 6-stage build plan (Stage 1 through Stage 6) and 3 Open Questions.
  - `DESIGN_SYSTEM.md` — Color palette (dark primary `#0B1220`, light `#F7F9FC`, accent `#38BDF8`), typography, spacing scale, component rules, responsive breakpoints.
  - `AI_DEV_INSTRUCTIONS.md` — Standing engineering rules (never invent metrics/tests, keep Gemini as explainer only, never judge video from a single frame, secrets in env only).
  - `START_HERE.md` — Developer/assistant handoff guide summarizing the 6 stages and reporting format.
  - `project file\*` & `project file.zip` — Duplicate copies of `README.md`, `DEVELOPMENT_PLAN.md`, `DESIGN_SYSTEM.md`, and `AI_DEV_INSTRUCTIONS.md` (verified identical via SHA-256 hash).
- **Skill files in project:** **None.** No project-local skill files or `.agents` / `.claude` / `.cursor` directories exist inside `D:\FyP Project`.
- **Note on `docs/` folder:** `README.md` Section 6 and `START_HERE.md` reference `docs/DEVELOPMENT_PLAN.md`, `docs/DESIGN_SYSTEM.md`, and `docs/AI_DEV_INSTRUCTIONS.md`, whereas in reality those files currently live in the project root (and `project file\`). `docs\` did not exist prior to this report (`docs/STAGE1_REPORT.md`).

---

## 4. Current Tech Stack

### Declared in `requirements.txt`

| Package | Version Constraint | Purpose in Codebase |
|---|---|---|
| `streamlit` | `>=1.36.0` | Web UI framework & multi-page state (`app.py`, `frontend/`) |
| `plotly` | `>=5.22.0` | Interactive charts (`frontend/pages/analytics.py`) |
| `pandas` | `>=2.0.0` | DataFrame aggregation for Analytics (`frontend/pages/analytics.py`) |
| `pillow` | `>=10.0.0` | Declared (not directly imported in current `.py` files) |
| `opencv-python-headless` | `>=4.9.0` | Image decode, Haar face detection, video metadata & frame sampling |
| `python-dotenv` | `>=1.0.1` | Loads `.env` in `backend/config.py` |
| `google-generativeai` | `>=0.7.0` | Gemini API client (`backend/gemini_service.py`) |
| `reportlab` | `>=4.2.0` | PDF generation (`backend/reports.py`) |
| `numpy` | `>=1.26.0` | Image byte buffer decoding & frame index linspace |

### Built-in / Implicit Stack
- **Database:** `sqlite3` (Python standard library) -> `data/detections.db` (`detections` table).
- **Classifier (intended, not yet wired):** EfficientNetB0 (`backend/config.py` defaults to `models/efficientnetb0_deepfake.pt`, suggesting PyTorch, though neither `torch`/`torchvision` nor `tensorflow` is in `requirements.txt`).
- **Styling:** Custom CSS (`frontend/styles/theme.css`).

### Observed Local Python Environment (`Python 3.11.9`)
- No `venv` or `.venv` exists in `D:\FyP Project` (a stale `C:\Users\Sanwal Khan\venv` exists on the machine pointing to a missing Python 3.14 executable).
- Global `Python 3.11.9` currently has `torch 2.2.2`, `torchvision 0.17.2`, `opencv-python 4.10.0.84`, `pillow 10.2.0`, `numpy 1.26.4`, `facenet-pytorch 2.5.3`, `face-recognition 1.3.0`, `dlib-bin 20.0.1.post1`.
- Global `Python 3.11.9` does **not** have `streamlit`, `plotly`, `pandas`, `python-dotenv`, `google-generativeai`, or `reportlab` installed (`where.exe streamlit` returned not found).
- `__pycache__` `.pyc` files exist in root, `backend/`, `frontend/`, `frontend/components/`, `frontend/pages/` compiled with `cpython-311` on `2026-12-15`.

---

## 5. Existing Features (Implemented in Code)

> Note: Existing features are verified by code inspection. Because `streamlit` and other `requirements.txt` packages are not yet installed in this environment, the live app was not executed in Stage 1.

1. **Application Shell & Navigation (`app.py`, `sidebar.py`, `header.py`, `state.py`, `theme.css`):**
   - 11-page navigation via `st.session_state["current_page"]`.
   - Top header showing page title, subtitle, and live system readiness pill (checks `get_model_status()` and `settings.gemini_configured`).
   - CSS token system (`theme.css`) defining dark and light variables, cards, metric tiles, badges, and responsive `@media (max-width: 768px)` header/padding adjustments.
2. **SQLite Persistence Layer (`backend/database.py`):**
   - Auto-creates `data/detections.db` and `detections` table with indexes on `created_at`, `label`, `media_type`.
   - Supports `insert_detection`, `list_detections` (limit/offset/search/filter), `count_detections`, `get_detection`, `delete_detection`, `clear_all_detections`, and `get_stats`.
3. **Image Upload & Face Crop Preview (`frontend/pages/image_detection.py`, `backend/face.py`):**
   - Accepts `jpg`, `jpeg`, `png`, decodes bytes with `cv2.imdecode`, detects largest frontal face via Haar Cascade (`haarcascade_frontalface_default.xml`), displays 180px face crop preview or fallback notice, calls `predict_image()`, persists record (even when `Unavailable`), and offers Gemini explanation button.
4. **Video Upload, Metadata & Frame Sampling (`frontend/pages/video_detection.py`, `backend/video.py`):**
   - Enforces 200 MB limit (`MAX_UPLOAD_MB = 200`), accepts `mp4`, `avi`, `mov`, `mkv`, `webm`.
   - Extracts duration, FPS, frame count, and resolution via `cv2.VideoCapture`.
   - Samples 4–24 evenly spaced frames (configurable slider, default 12) and renders them in a 4-column preview grid.
   - Calls `predict_video_frames()` stub and records metadata (`frames_sampled`, `sampled_frame_indices`, etc.) in SQLite.
5. **Detection Results & PDF Export (`frontend/pages/detection_results.py`, `frontend/pages/reports.py`, `backend/reports.py`):**
   - Inspects session `last_result` or any saved DB record, displays raw `meta` JSON, triggers Gemini explanation, and generates/downloads A4 PDFs stored in `data/reports/`.
6. **Analysis History (`frontend/pages/analysis_history.py`):**
   - Filename search (`LIKE`), filters (`media_type`, `label`), 10-row pagination, jump-to-detail (`View`), and two-step delete confirmation (`Delete` -> `Confirm` / `Cancel delete`).
7. **Analytics (`frontend/pages/analytics.py`):**
   - Reads real DB stats and records; plots Result Distribution (donut), Media Type Breakdown (bar), Analyses Over Time (line), and Confidence Distribution (histogram) via Plotly; conditionally loads `metrics.json` for scalar metrics and confusion matrix heatmap.
8. **AI Assistant (`frontend/pages/ai_assistant.py`, `backend/gemini_service.py`):**
   - Session-only multi-turn chat grounded in `last_result` context, 5 suggested prompt buttons, clear chat, and strict system instruction preventing Gemini from overriding classifier labels.
9. **Model Information, Settings, About (`model_information.py`, `settings.py`, `about.py`):**
   - Transparently labels missing weights/metrics as `Unavailable`, masks `GEMINI_API_KEY` (`Set (ABCD…WXYZ)`), provides checkbox-gated `Clear all history`, and includes academic/ethical disclaimers.

---

## 6. Missing Features (Required vs Current State)

1. **Trained EfficientNetB0 Weights & Inference Pipeline:**
   - No model weight file exists in `models/`.
   - `backend/detector.py` `load_model()` and `predict_image()` do not load any ML framework or run preprocessing/inference.
   - `predict_video_frames()` does not run frame-by-frame inference or compute real aggregation (`video_detection.py` passes `[]`).
2. **Real Evaluation Metrics (`metrics.json`):**
   - No evaluation metrics file exists in `models/` or `data/`.
3. **Environment Setup & `.env`:**
   - No virtual environment (`venv`), no installed `requirements.txt` packages in Python 3.11.9, and no `.env` file with `GEMINI_API_KEY`.
4. **Persistent AI Explanations:**
   - Explanations generated by Gemini are not saved to SQLite (`detections` table lacks an `explanation` column), so `Reports` PDFs generated from DB records omit explanations.
5. **Face-Crop Preprocessing Integration & Fallback in Classifier:**
   - `face.py` is currently used only for UI preview in `image_detection.py`; neither image nor video inference applies face cropping with full-frame fallback before classification.
6. **Clean `docs/` Directory & Git Initialization:**
   - `DEVELOPMENT_PLAN.md`, `DESIGN_SYSTEM.md`, and `AI_DEV_INSTRUCTIONS.md` are at root (and duplicated in `project file/` and `project file.zip`) rather than in `docs/` as planned in `README.md`.
   - No `.git` repository is initialized yet (referenced in `START_HERE.md`).
7. **Automated or Manual Test Suite & Verification Records:**
   - No test files or recorded Stage 6 test results exist.

---

## 7. Problems and Risks (Confirmed vs Possible)

### Confirmed Problems (Verified in Files / Environment)

1. **Classifier Completely Disconnected (`backend/detector.py`):**
   - `models/` is empty (`efficientnetb0_deepfake.pt` missing).
   - `load_model()` (lines 39–54) unconditionally returns `(None, ...)`.
   - `predict_image()` (line 82) raises `RuntimeError("Model loaded but inference path is not implemented.")` if a model were returned.
   - `predict_video_frames()` (lines 85–111) always returns `"Unavailable"`, and `frontend/pages/video_detection.py` (line 114) passes an empty list `[]` instead of the sampled frames.
2. **App Cannot Run in Current Environment (`requirements.txt` vs Python 3.11.9):**
   - `streamlit`, `plotly`, `pandas`, `python-dotenv`, `google-generativeai`, and `reportlab` are not installed (`where.exe streamlit` fails).
   - `requirements.txt` omits the deep learning runtime (`torch`/`torchvision` or `tensorflow`) needed to load an EfficientNetB0 model.
   - Global Python already has `opencv-python==4.10.0.84` installed, whereas `requirements.txt` specifies `opencv-python-headless>=4.9.0`; installing into global Python would create a dual-package `cv2` conflict.
3. **Light Theme Toggle Will Not Switch Colors (`app.py`, `theme.css`):**
   - `app.py` (lines 72–84) attempts to set `data-theme` on `documentElement` using `<script>` tags inside `st.markdown(..., unsafe_allow_html=True)`, which Streamlit strips/does not execute as live JS.
   - `app.py` (line 78) places `.theme-{theme}` on an empty sibling `<div id="theme-root">`, while `theme.css` (lines 2–4, 31–32) expects `.theme-light` or `[data-theme="light"]` to be an ancestor of `.stApp`. Because `:root` defines dark variables (line 2), light mode CSS variables will not cascade to `.stApp`.
4. **Unescaped HTML Injection Points in Frontend Templates:**
   - `frontend/pages/overview.py` (lines 83, 86), `frontend/pages/ai_assistant.py` (lines 40–43), `frontend/pages/settings.py` (line 56), and `frontend/pages/reports.py` (line 90) interpolate dynamic values (`filename`, `label`, `model_name`, `gemini_model`, `p.name`) into `unsafe_allow_html=True` HTML strings without `html.escape()`.
5. **ReportLab XML Escaping Bug (`backend/reports.py`):**
   - Line 99 passes `record.get("message")` directly to `Paragraph(...)` without escaping `&`, `<`, or `>` (unlike `explanation` on lines 106–112). Any message containing `<`, `>`, or `&` will crash PDF generation.
6. **AI Explanation Lost Across Pages / PDFs (`backend/database.py`, `frontend/pages/reports.py`):**
   - `detections` table has no `explanation` column. Explanations generated on `Image Detection`, `Video Detection`, or `Detection Results` live only in `st.session_state["last_result"]`, so `Reports` (`get_detection(selected_id)`) will never include them in generated PDFs.
7. **Repeated Disk Writes & Re-decoding on Streamlit Reruns (`frontend/pages/video_detection.py`, `backend/video.py`):**
   - `read_video_metadata()` writes a temp file and opens `cv2.VideoCapture`; `sample_frames()` calls `read_video_metadata()` a second time (writing temp file #2) and writes temp file #3 for frame extraction — writing up to 200 MB to disk 3 times per upload and repeating on every widget rerun (e.g., slider adjustment or explanation click).
8. **Missing `cv2` Guard in `backend/video.py`:**
   - Lines 14–17 set `cv2 = None` if import fails, but lines 26, 75, and 124 call `cv2.VideoCapture` / `cv2.cvtColor` without checking `if cv2 is None:`.
9. **Relative CSS Path Fragility (`app.py` line 46):**
   - `css_path = "frontend/styles/theme.css"` fails if `streamlit run` is invoked from outside `D:\FyP Project`.
10. **Duplicated Logic & Duplicate Docs:**
    - `_load_metrics_file()` is duplicated verbatim in `analytics.py` and `model_information.py`.
    - Identical markdown docs exist at root, in `project file/`, and in `project file.zip`, while `docs/` was missing.

### Possible Risks (Unverified / Conditional Until Runtime or Model Arrival)

1. **Model Architecture & Weight Format Mismatch:**
   - `backend/config.py` defaults to `models/efficientnetb0_deepfake.pt`, while `D:\deep Fake face detection\models\model.py` uses `models/best_model.pth` (PyTorch `torchvision.models.efficientnet_b0` with a custom 2-layer head `1280 -> 256 -> 1`, `IMAGE_SIZE=224`, ImageNet mean/std). If the final trained weights use Keras `.h5`/`.keras` or a different PyTorch `state_dict` / input normalization / label convention (`0=Fake, 1=Real` vs `0=Real, 1=Fake`), loading or accuracy will fail unless matched explicitly.
2. **Gemini Legacy SDK & Model Lifecycle (`google-generativeai` + `gemini-1.5-flash`):**
   - `backend/gemini_service.py` uses the legacy `google-generativeai` package and defaults `GEMINI_MODEL` to `gemini-1.5-flash`. Newer API keys or Google AI Studio updates may deprecate/retire `gemini-1.5-flash` (returning 404/unsupported) or require migrating to `google-genai`.
3. **Haar Cascade Face Detection Misses:**
   - `backend/face.py` uses `haarcascade_frontalface_default.xml`, which can miss angled/profile, low-light, or partially occluded faces and produce false positives.
4. **OpenCV Video Codec & Seeking Variability:**
   - Container support (`mp4`, `avi`, `mov`, `mkv`, `webm`) depends on codecs inside `opencv-python-headless` / FFmpeg; variable-frame-rate `.webm`/`.mov`/H.265 videos may fail `CAP_PROP_POS_FRAMES` seeking or misreport `CAP_PROP_FRAME_COUNT`.
5. **Plotly Chart Contrast in Light Theme (`analytics.py`):**
   - `_chart_layout()` hardcodes `#8A96AD` font color, which may have low contrast if light theme is fixed.
6. **Mobile Table Layout (`analysis_history.py`):**
   - The 8-column `st.columns([0.6, 1.6, 1.5, ...])` grid does not collapse cleanly on `<768px` mobile widths.
7. **SQLite Schema Evolution:**
   - `init_db()` uses `CREATE TABLE IF NOT EXISTS`; adding columns (like `explanation`) later requires explicit `ALTER TABLE` migration logic so existing `detections.db` files don't break.

---

## 8. Gemini Integration Status

- **Implementation Status:** **Code complete, currently unconfigured locally.**
- **How it works (`backend/gemini_service.py`):**
  - Reads `GEMINI_API_KEY` (required) and `GEMINI_MODEL` (optional, default `"gemini-1.5-flash"`) via `backend/config.py`.
  - Never exposes the API key in the UI (`settings.py` `_mask_key` shows only first/last 4 chars).
  - Enforces the core rule in both `_build_explanation_prompt()` and `chat_about_result()` system instructions: *the classifier has already made the decision; Gemini only explains the result and limitations, and never decides Real/Fake*.
  - Handles missing keys, API auth errors, quota/429 rate limits, network timeouts, and empty responses with friendly messages.
- **Current Gaps:**
  - `.env` does not exist yet, so `GEMINI_API_KEY` is unset (`Not configured`).
  - `google-generativeai` is not yet installed in Python 3.11.9.
  - Generated explanations are kept only in `st.session_state["last_result"]`, not persisted to SQLite.
  - Uses legacy `google-generativeai` SDK and `gemini-1.5-flash` default.

---

## 9. Model Integration Status

- **Implementation Status:** **Stubbed (`Unavailable` across image and video pipelines).**
- **Current Behavior (`backend/detector.py`, `backend/config.py`):**
  - `get_model_status()` checks if `MODEL_PATH` (default `D:\FyP Project\models\efficientnetb0_deepfake.pt`) exists. Because `models/` is empty, it returns `available: False`.
  - `load_model()` returns `(None, ...)` even if the file exists.
  - `predict_image()` returns `PredictionResult(label="Unavailable", confidence=None, score_fake=None, ...)` when `model is None`, and raises `RuntimeError` if `model` were non-None.
  - `predict_video_frames()` unconditionally returns `Unavailable`.
- **External Model Reference Found:**
  - `D:\deep Fake face detection\models\model.py` contains a complete PyTorch `DeepfakeDetector` (`torchvision.models.efficientnet_b0`, single-logit binary head, `sigmoid(logit) = P(fake)`, `IMAGE_SIZE = 224`, ImageNet normalization, plus `GradCAM`), expecting `models/best_model.pth`. It is **not** currently connected to `D:\FyP Project` and has no weights file on disk.

---

## 10. Recommended Frontend Architecture

The current modular structure (`app.py` -> `frontend/state.py` + `frontend/components/` + `frontend/pages/` + `frontend/styles/theme.css`) already matches `README.md` Section 6 and is well-separated from `backend/`. Recommended refinements for Stage 2 and Stage 5:

1. **Fix Theme Switching (`app.py`, `theme.css`):**
   - Replace the non-executing `<script>` markdown tags with a CSS-only `:has(#theme-root.theme-light)` selector or `st.components.v1.html` / Streamlit `st.html` + CSS scope so toggling dark/light actually updates `.stApp` and sidebar variables cleanly.
2. **Harden HTML Rendering (`frontend/components/ui.py`, pages):**
   - Escape all dynamic strings (`filename`, `model_name`, `gemini_model`, `label`, timestamps) with `html.escape()` before injecting into `unsafe_allow_html=True`.
3. **Deduplicate & Theme-Aware Plotly (`frontend/components/charts.py`):**
   - Move `_load_metrics_file()` into a shared helper (or `backend/detector.py`) and make Plotly chart text/grid colors react to `get_theme()`.
4. **Responsive History & Caching (`analysis_history.py`, `video_detection.py`):**
   - Replace or adapt the 8-column `st.columns` table on narrow viewports with horizontal scroll or compact cards, and cache video metadata/frame sampling in `st.session_state` keyed by file hash + `max_frames` to prevent re-decoding on every rerun.

---

## 11. Recommended Backend Improvements

1. **Wire Real EfficientNetB0 Loader & Contract (`backend/detector.py`):**
   - Implement `@st.cache_resource` (or module-level singleton cache) in `load_model()` once the exact trained weight format (`.pt`/`.pth` PyTorch vs `.h5`/`.keras` TensorFlow) and preprocessing spec (input size, BGR->RGB, normalization, label mapping, threshold) are confirmed.
   - Integrate `face.crop_primary_face()` into preprocessing with explicit fallback to full image (recording `face_detected: bool` in `meta`).
2. **Implement True Video Frame Aggregation (`backend/detector.py`, `backend/video.py`):**
   - Fix `video_detection.py` to pass actual sampled frames to `predict_video_frames()`.
   - Eliminate duplicate temp-file writes by computing metadata and sampling frames in a single `cv2.VideoCapture` pass, and add an explicit `if cv2 is None:` check.
   - Implement documented frame aggregation (e.g., mean fake probability + fake-frame ratio, never single-frame verdict).
3. **Persist Explanations & Migrate Schema (`backend/database.py`):**
   - Add an `explanation TEXT` column to `detections` (with safe `ALTER TABLE detections ADD COLUMN explanation TEXT` migration check in `init_db()`) and an `update_explanation(det_id, text)` function so PDFs generated from `Reports` include saved explanations.
4. **Fix PDF Escaping & Clean Up `requirements.txt` (`backend/reports.py`, `requirements.txt`):**
   - Escape `&`, `<`, `>` in `record["message"]` (and any other `Paragraph` text) in `reports.py`.
   - Add the required deep learning package(s) (e.g., `torch`, `torchvision` if PyTorch) to `requirements.txt` and ensure installation happens in a clean project `.venv` to avoid `opencv-python` vs `opencv-python-headless` conflicts.
   - Consider upgrading `google-generativeai` -> `google-genai` and updating the default `GEMINI_MODEL` if needed.

---

## 12. Startup Instructions (From Real Files)

> **Verified Entry File:** `D:\FyP Project\app.py`  
> **Note:** Dependencies are **not yet installed** in the current environment and `.env` does **not** exist yet. Use a virtual environment inside `D:\FyP Project` to isolate dependencies from global Python packages (especially `opencv-python`).

```powershell
# 1. Open project root
cd "D:\FyP Project"

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install declared dependencies
pip install -r requirements.txt
# (Add torch/torchvision or tensorflow once classifier weights format is confirmed)

# 4. Create .env from .env.example and set GEMINI_API_KEY
Copy-Item .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_real_key_here
# Optional overrides supported by backend/config.py:
# GEMINI_MODEL=gemini-1.5-flash
# MODEL_PATH=models/efficientnetb0_deepfake.pt

# 5. Place trained EfficientNetB0 weights at models/efficientnetb0_deepfake.pt (or MODEL_PATH)

# 6. Run the Streamlit app
streamlit run app.py
```

---

## 13. Roadmap

Following `DEVELOPMENT_PLAN.md`:

- **Stage 1 — Inspect and Report (Current — Complete, awaiting approval):**
  - Project audited; `docs/STAGE1_REPORT.md` delivered.
- **Stage 2 — Design System and Shell:**
  - Fix dark/light theme switching in `app.py` + `theme.css`, consolidate `docs/` folder structure, harden `ui.py` HTML escaping, verify 11-item sidebar & header shell.
- **Stage 3 — Pages & UI Integration:**
  - Connect remaining UI enhancements across all 11 pages in plan order (Image Detection -> Detection Results -> Analysis History -> Overview -> Video Detection -> Reports -> AI Assistant -> Analytics -> Model Information -> Settings -> About), add explanation persistence & video caching.
- **Stage 4 — Backend Connection:**
  - Confirm trained weights format (`.pt`/`.pth` vs `.h5`/`.keras`), wire `detector.py` preprocessing + face fallback + inference, implement single-pass video sampling + documented frame aggregation, verify `gemini_service.py` SDK/model, verify SQLite schema migration and PDF escaping.
- **Stage 5 — Responsive & Interaction Polish:**
  - Test desktop/laptop/tablet/mobile breakpoints, fix `Analysis History` table overflow on mobile, make Plotly charts theme-aware, verify all loading/empty/error states and input validation.
- **Stage 6 — Testing:**
  - Execute full manual/automated checklist (routes, valid/invalid/no-face/corrupted images, valid/unsupported/short/long videos, Gemini success/missing-key/rate-limit/network, DB CRUD, PDF export, dark/light themes, clean terminal) and record real test results only.

---

## 14. Final Recommendations & Answers to Open Questions

### Answers to `DEVELOPMENT_PLAN.md` Open Questions

1. **Is there a real evaluation file (`metrics.json`, notebook output) for the Analytics page?**
   - **No.** Neither `models/metrics.json` nor `data/metrics.json` exists in `D:\FyP Project`, and no `metrics.json` or training notebook output was found anywhere on `D:\`.
2. **Which video frame aggregation is acceptable for the report (for example mean probability plus a minimum fake-frame ratio)?**
   - **Current code:** None is implemented (`predict_video_frames` is a stub returning `Unavailable`, and `video_detection.py` passes `[]`).
   - **Documented plan in codebase:** `backend/detector.py`, `video_detection.py`, and `model_information.py` specify **mean fake probability across evenly sampled frames + fake-frame ratio** (never a single-frame verdict). A practical rule for Stage 4 (pending your confirmation and validation against the real model) is: sample $N$ evenly spaced frames (e.g., 12), compute $p_i = P(\text{fake})$ per frame, compute $\bar{p} = \text{mean}(p_i)$ and $r = \frac{\text{count}(p_i \ge 0.5)}{N}$, and classify as **Fake** if $\bar{p} \ge 0.5$ **and/or** $r$ meets a documented minimum fake-frame ratio (e.g., $r \ge 0.30$ with at least 2 frames, to avoid single-frame false positives).
3. **Which video formats does the current backend actually decode?**
   - **UI Uploader (`video_detection.py` line 40):** Accepts `mp4`, `avi`, `mov`, `mkv`, `webm`.
   - **Backend Decoder (`video.py`):** Passes bytes via a temporary file to `cv2.VideoCapture` (OpenCV). No format-specific decoder exists beyond OpenCV's bundled FFmpeg backend. Because `streamlit` and `opencv-python-headless` are not yet installed in a project venv and no live test was run in Stage 1, actual codec decoding across `.mp4`, `.avi`, `.mov`, `.mkv`, and `.webm` is **untested** and will be verified in Stage 4/Stage 6.

### Key Decisions Needed from You Before Stage 2

1. **Model Weights & Origin:** Do you already have trained EfficientNetB0 weights (or is `D:\deep Fake face detection\models\model.py` the model architecture you plan to train/use)? Knowing whether the final model is PyTorch (`.pt`/`.pth`) or Keras/TensorFlow (`.h5`/`.keras`) determines `requirements.txt` and `backend/detector.py`.
2. **Duplicate Docs Cleanup:** May Stage 2 move/consolidate `DEVELOPMENT_PLAN.md`, `DESIGN_SYSTEM.md`, and `AI_DEV_INSTRUCTIONS.md` into `docs/` (matching `README.md` Section 6) and leave `README.md` + `START_HERE.md` at root?
3. **Approval to Proceed:** Please review this report and confirm if you approve starting **Stage 2 (Design System and Shell)**.
