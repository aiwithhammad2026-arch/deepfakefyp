# Bug and issue report

Checked by: compiling every file, reading all code, and running the backend (database, Gemini error mapping,
PDF reports, video sampling, detector fallback) in a test environment. Streamlit pages and PyTorch could not be run
there (no internet), so those fixes are by code review and the training scripts are untested with real PyTorch.

## Blockers (project would not run or could not be finished)
| # | Issue | Status |
|---|---|---|
| 1 | `.venv` was shipped inside the zip (485 MB, Windows-only, bound to `D:\FyP Project` and another user's Python). It cannot work on another machine. | Removed. `setup.bat` recreates it. |
| 2 | `.env` contained a real Gemini API key. | Removed. **Revoke that key and create a new one.** |
| 3 | `models/best_model.pth` does not exist, so every prediction is "Unavailable". `models/model.py` points to a `training/train.py` that was never written. | Added `training/train.py`, `training/evaluate.py` (+ data, metrics, preprocess). |
| 4 | `model_information.py` imported `models.model` (and so `torch`) at startup. If PyTorch is missing or its DLL fails, the whole app crashed instead of showing "Unavailable". | Fixed: constants come from `backend/detector.py`. |
| 5 | `requirements.txt`: `torch==2.6.0+cpu` fails on macOS; `streamlit>=1.36` but code needs 1.68 features (`st.iframe`, `width="stretch"`, theme sections). Streamlit 1.68 needs Python 3.11+. | Fixed (platform markers, `streamlit>=1.68.0`, noted in README). |

## Bugs (confirmed by running them)
| # | File | Issue | Fix |
|---|---|---|---|
| 6 | `backend/database.py` | DB connections never closed (200 calls leaked 400 file handles; locks `detections.db` on Windows). | `_db()` context manager always closes. |
| 7 | `backend/database.py` | History search treated `_` and `%` as wildcards (searching `_` matched every file). | Wildcards escaped. |
| 8 | `backend/gemini_service.py` | Error mapper matched substrings: any message containing "generate" or "moderate" was reported as "rate limit". Bad-request errors were reported inconsistently. | Rewritten using HTTP/gRPC status codes and whole-word matching. |
| 9 | `backend/reports.py` | Video PDF reports: long metadata (frame scores, frame indices, aggregation text) ran off the page and was cut. | Cells wrap; long values truncated. |
| 10 | `frontend/pages/analytics.py` | `loss` shown as a percentage; timestamps parsed without a format (pandas can turn mixed ISO strings into NaT). | Fixed. |
| 11 | `frontend/pages/video_detection.py` | SHA-256 of up to 200 MB recomputed on every click, making the page freeze. | Uses Streamlit's `file_id`. |
| 12 | `app.py` | Header showed "DB: Unavailable" on first run because the DB was created later. No page title. | `init_db()` at start, `page_title` added. |
| 13 | History / Settings | Success message vanished instantly because `st.rerun()` followed it. | Uses `st.toast`. |
| 14 | `frontend/pages/settings.py` | Used `os.sys` (accidental, not a public API). | `import sys`. |
| 15 | `models/` | No `__init__.py`. | Added. |

## Not changed, for you to decide
- `About` page and README say **Developer: Hammad**. Change to your name if that is wrong (`frontend/pages/about.py`).
- README previously listed Overview, Video Detection and Analytics as "not built"; they are built.
- Haar face detection is weak (frequent full-image fallback). A stronger detector (MediaPipe / MTCNN / RetinaFace) is the best upgrade after training.
- `torch.load` falls back to `weights_only=False` for old checkpoints: only load weight files you trust.
- Predictions on unseen deepfake generators will be less reliable; report this honestly in your thesis (the app already says so).
- `docs/STAGE1_REPORT.md` is a historical report and still mentions old defaults.
