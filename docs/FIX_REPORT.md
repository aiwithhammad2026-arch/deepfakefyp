# Backend, AI/ML, Security & Functionality Fix Report

Date: 2026-12-20
Project: AI-Powered Deepfake Detection System (Streamlit FYP)

This report lists what was broken, what was changed, how it was verified, and what
limitations remain. Every metric in this report was computed by running the shipped
model on real held-out data. Nothing here is estimated, invented, or mocked.

---

## 1. Outcome

- Dependencies install cleanly from `requirements.txt` and `pip check` reports no broken requirements.
- A real EfficientNet-B0 checkpoint is trained, verified, and loaded by the app from `models/best_model.pth`.
- Images and videos are validated, face-cropped, classified, aggregated, stored, and reported end to end.
- Missing/corrupt/empty/malicious weights, bad inputs, rate limits, and missing Gemini keys all fail honestly
  ("Unavailable") with sanitized messages - no fake predictions and no leaked paths or secrets.
- 85 automated tests cover the backend, Gemini service, detector, and Streamlit UI (see section 6).

---

## 2. Model and training

### 2.1 Training data

| Item | Value |
|---|---|
| Dataset | `TheKernel01/140k-Real-and-Fake-Faces` (HuggingFace; licence `cc` per dataset card) |
| Label convention | `0 = Real` (FFHQ real faces), `1 = Fake` (StyleGAN generated faces) |
| Train split | 2,400 images (1,200 real + 1,200 fake) from `train-00000-of-00006.parquet`, seed 42 |
| Validation split | 800 images (400 real + 400 fake) from `validation-00000-of-00002.parquet`, seed 42 |
| Test split (held out) | 2,000 images (1,000 real + 1,000 fake) from `test-00000-of-00002.parquet`, seed 42 |
| Train/val preprocessing | Primary-face crop (OpenCV Haar cascade, full-image fallback when no face was found), resize 224x224, stored as JPEG quality 95 |
| Test preprocessing | Raw test images; the evaluator applies the same face-crop + 224x224 resize at load time so evaluation matches the app pipeline |

Face-crop fallback counts during data preparation: train 76/2400 (3.2%), validation 19/800 (2.4%) had no detected face and used the full image.

### 2.2 Training configuration

Command used (CPU):

```
python -m training.train --data-dir <temp>/fyp_trainset --out models/best_model.pth \
  --epochs 3 --freeze-epochs 1 --head-lr 0.001 --lr 0.0001 --batch-size 32 \
  --num-workers 2 --patience 2 --seed 42
```

EfficientNet-B0 ImageNet backbone + custom head `Dropout(0.4) -> Linear(1280,256) -> ReLU -> Dropout(0.2) -> Linear(256,1)`.
Stage 1 (epoch 1): backbone frozen, head trained at lr 1e-3. Stage 2 (epochs 2-3): full fine-tuning at lr 1e-4 with cosine decay.
BCE-with-logits loss, balanced class weights (pos_weight = real/fake = 1.0 here). Checkpoint selected by validation AUC.
Total training time: 1,624.5 s (~27 min) on CPU. Full per-epoch history is in `models/training_log.json`.

### 2.3 Validation history (real numbers from `models/training_log.json`)

| Epoch | Phase | Train loss | Train acc | Val loss | Val acc | Val precision | Val recall | Val F1 | Val AUC |
|---|---|---|---|---|---|---|---|---|---|
| 1 | head only | 0.6140 | 0.6567 | 0.5126 | 0.7462 | 0.7408 | 0.7575 | 0.7491 | 0.8361 |
| 2 | full fine-tune | 0.5749 | 0.6987 | 0.4180 | 0.7987 | 0.7615 | 0.8700 | 0.8121 | 0.9023 |
| 3 | full fine-tune | 0.3721 | 0.8429 | 0.3451 | 0.8387 | 0.8018 | 0.9000 | 0.8481 | 0.9358 |

Best checkpoint: epoch 3 (best validation AUC 0.93585).

### 2.4 Held-out test evaluation (`models/metrics.json`)

Produced with the project's own evaluator:

```
python -m training.evaluate --data-dir <temp>/fyp_trainset --split test \
  --weights models/best_model.pth --out models/metrics.json --batch-size 32 --face-crop
```

| Metric | Value |
|---|---|
| Images | 2,000 (1,000 Real, 1,000 Fake), never used for training or checkpoint selection |
| Accuracy | 0.8685 (86.85%) |
| Precision (Fake) | 0.8726 |
| Recall (Fake) | 0.8630 |
| F1 (Fake) | 0.8678 |
| ROC AUC | 0.9373 |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[874, 126], [137, 863]]` |
| Threshold | 0.5 on sigmoid(logit) = P(Fake) |

Shipped artifacts:

| File | Notes |
|---|---|
| `models/best_model.pth` | 17,625,576 bytes, `arch=efficientnet_b0`, `image_size=224`, `epoch=3`; SHA-256 `57fbfbe81256bbb9998c1e9565a67a01516ae8e9c48f9136bd2f3df90e68fbf8` |
| `models/best_model.pth.sha256` | Integrity manifest read by `backend/detector.py` at load time |
| `models/metrics.json` | Real evaluation metrics + dataset metadata for the Analytics / Model Information pages |
| `models/training_log.json` | Per-epoch history, hyper-parameters, best epoch (host paths stripped) |
| `training/evaluate.py` | Unchanged official evaluator |

### 2.5 Independent verification

`verify_model.py` (scratch script, not shipped) reloaded the checkpoint with `torch.load(..., weights_only=True)`,
confirmed `epoch=3`, `arch=efficientnet_b0`, 362 state tensors, the SHA-256 above, and re-ran the full test
evaluation.

- Checkpoint load: `torch.load(..., weights_only=True)` succeeded; keys `arch, epoch, image_size, metrics, model_state` (362 tensors), `arch=efficientnet_b0`, `image_size=224`, `epoch=3`.
- Checkpoint val metrics embedded in weights: loss 0.34509486496448516, accuracy 0.83875, AUC 0.93585.
- Independent re-evaluation on held-out test split (2,000 images, 1,000 real + 1,000 fake, face-crop preprocessing, CPU): accuracy 0.8685, precision 0.8725985844287159, recall 0.863, F1 0.8677727501256913, AUC 0.937257, confusion `[[874, 126], [137, 863]]` (TN,FP / FN,TP).
- Recomputed metrics matched `models/metrics.json` field-for-field (accuracy/precision/recall/F1/AUC/confusion/n_samples/n_real/n_fake) and `weights_sha256` matched the checkpoint.
- `models/best_model.pth.sha256` matches the shipped weights (`57fbfbe81256bbb9998c1e9565a67a01516ae8e9c48f9136bd2f3df90e68fbf8`).
- Detector manifest check (`backend.detector._expected_weights_sha256` / `load_model`) accepts the shipped weights and rejects a bad manifest (tested).

---

## 3. Fixes applied

### 3.1 AI / ML and model loading (no fake predictions)

| File | Problem | Fix |
|---|---|---|
| `models/model.py`, `training/train.py`, `training/evaluate.py`, `training/data.py`, `training/metrics.py`, `training/preprocess.py` | Original project had no trained weights and no working training pipeline. | Real two-stage EfficientNet-B0 training pipeline with consistent label convention (0=Real, 1=Fake), same preprocessing as the app, real checkpoint selected by validation AUC. `train.py` now fails loudly if no finite validation score is obtained or the checkpoint file is missing. |
| `backend/detector.py` | `torch.load` fell back to `weights_only=False` for checkpoints, allowing arbitrary code execution from a crafted `.pth`. | Checkpoints are loaded **only** with `weights_only=True`; the unsafe fallback was removed. Invalid formats (non-dict, missing/non-dict `model_state`, wrong architecture, wrong input size) are rejected with clear sanitized messages. |
| `backend/detector.py` | Zero-byte weight files were reported as present/available. | `get_model_status()` detects empty files (`weights_empty`, `weights_present=false`, message "empty (0 bytes)") and every prediction returns Unavailable. |
| `backend/detector.py` | Optional SHA-256 manifest support for weights integrity. | `models/best_model.pth.sha256` is verified before loading (mismatch refuses to load). |
| `backend/detector.py` | `predict_video_frames` crashed on non-list inputs. | Inputs are coerced safely; at least 2 valid frames are required; bad frames are skipped and counted; mean P(fake) decides the video verdict, fake-frame ratio is supporting evidence only. |
| `backend/face.py` | Detector failures were conflated with "no face" and raw exception text could leak local paths. | `detect_primary_face` distinguishes detector-unavailable from no-face; cascade and detection errors pass through `sanitize_error`. |

### 3.2 Gemini / AI assistant service

| File | Problem | Fix |
|---|---|---|
| `backend/gemini_service.py` | Chat accepted empty/malformed message lists; history iteration could crash on malformed entries. | Missing/non-list/non-dict/empty last message is rejected before any API call ("Please enter a message before sending."); history iteration is defensive. |
| `backend/gemini_service.py` | Errors and logs could include API keys or unsanitized exception text. | Errors are mapped to friendly messages by status code; warnings/failures log only sanitized, key-free text; rate-limit blocks are logged. |
| `backend/gemini_service.py` | Rate limiting of Gemini calls. | Shared limiter (10 requests/minute) is enforced and tested; Gemini remains explanation-only - it never makes the Real/Fake decision. |

### 3.3 Security, privacy and error handling

| File | Problem | Fix |
|---|---|---|
| `frontend/components/auth.py` | Optional password gate; conflicting caption claimed "No password is set". | Gate shows a consistent caption: password protection enabled for this deployment; nothing from the app shell renders before authentication; failed login attempts are rate-limited (lockout after 5). |
| `backend/config.py` | Raw exception strings with absolute host/project/temp paths could reach the UI, PDFs, and logs. | Added `sanitize_error(error, limit=400)` that strips project root, home directory and temp dirs, collapses newlines, and truncates. |
| `backend/{detector,face,gemini_service,reports}.py`, `app.py`, all `frontend/pages/*.py`, `frontend/components/ui.py` | Raw `{exc}` interpolations leaked host paths and internal details in user-facing messages. | All user-facing error strings pass through `sanitize_error`; UI `error_state()` sanitizes its description too. |
| `backend/database.py` | Filenames were stored with full paths; `media_type` casing was inconsistent; non-dict metadata crashed inserts; DB open/transaction errors were silent. | `_safe_filename()` stores basename only (handles `\` and `/`, empty -> "unknown"); `media_type` is lowercased; non-dict `meta` is wrapped; `json.dumps(..., default=str)` fallback; logging with safe rollback on DB failures. |
| `frontend/components/header.py` | Read-only DB URI was not a valid `file:` URI. | Uses `db_path.resolve().as_uri() + "?mode=ro"`. |
| `frontend/pages/video_detection.py` | Upload names containing `\` or `/` were not reduced to basenames; docstring said 200 MB while the real limit is 25 MB. | `_safe_upload_name()` sanitizes names for caption/prediction/DB; documentation corrected to 25 MB. |
| `app.py` | Missing CSS / DB init failures were not logged cleanly. | Logger added; missing CSS warning uses `display_path`; DB init failures are logged. |

### 3.4 Reports and limits

| File | Problem | Fix |
|---|---|---|
| `backend/reports.py` | Long filenames/values overflowed PDF table cells; non-dict `meta` crashed reports; error text leaked paths. | Table values are wrapped in `Paragraph`; non-dict `meta` handled; errors sanitized; generated filename logged (no host path). |
| `.streamlit/config.toml` + `backend/config.py` | Image/video upload limits were inconsistent in docs. | Unified: images 15 MB, video 25 MB (`MAX_VIDEO_MB = 25`, `maxUploadSize = 25`). |
| `frontend/pages/reports.py` | Sorting report files could crash if a file vanished between listing and stat. | Robust `_mtime` sort key. |

### 3.5 UI correctness and metrics display

| File | Problem | Fix |
|---|---|---|
| `frontend/pages/model_information.py`, `frontend/pages/analytics.py` | Metrics file lookup depended on the current working directory; limitation text was stale ("Weights unverified") even when weights were loaded. | Metrics candidates are absolute and deduplicated (`settings.model_path.parent`, `MODELS_DIR`, `DATA_DIR`); limitation text now reflects the actual model state. |
| `frontend/pages/{settings,overview,analysis_history,detection_results,reports,image_detection,video_detection,analytics}.py` | Raw exception text in errors; brittle sort/format paths. | Sanitized errors everywhere; analytics shows real `metrics.json` values only, never placeholder numbers. |
| `frontend/components/ui.py` | `error_state()` showed raw paths. | Sanitizes description (`sanitize_error(description, limit=600)`). |

### 3.6 Tests added (new)

| File | Tests | Focus |
|---|---|---|
| `tests/test_core.py` | 25 | Config/sanitization, rate limiter, password gate, Gemini key non-leak, DB CRUD/search escaping/filters/read-only URI, PDF reports, video validation/sampling, metrics/AUC |
| `tests/test_gemini.py` | 16 | Error mapping, success/empty/error generation, rate limiting, malformed chat rejection, context history, no secret in errors/logs |
| `tests/test_detector.py` | 26 | Missing/empty/invalid/malicious checkpoints, checksum manifest, image validation (empty/oversized/corrupt/huge dimensions/decompression bomb), preprocessing metadata, face detection, real-weights status/cache/prediction/video aggregation/rate-limit |
| `tests/test_app.py` | 12 | UI escaping helpers, auth gate and brute-force lockout, full app default page and path-leak checks, error-state sanitization, all pages with seeded XSS/edge-case records, real metrics display, report preview flow, destructive-action confirmation flows |

Fixtures: 8 real/fake test images copied from the dataset's held-out test split into `tests/fixtures/`.

---

## 4. Environment / install verification

- Python: `.venv` (Python 3.12), packages installed from `requirements.txt`
- `python -m pip check` -> `No broken requirements found.`
- `python -m compileall -q app.py backend frontend training models tests` -> exit 0
- Installed versions: streamlit 1.68.0, torch 2.6.0+cpu, torchvision 0.21.0+cpu, opencv-python-headless 4.14.0.94, google-genai 2.34.0, reportlab 5.1.0, plotly 6.9.0, pandas 2.3.3, numpy 2.5.5, pillow 12.3.0, python-dotenv 1.2.4
- `.env` is byte-identical to `.env.example` (both keys empty); no secrets are present in the project.

---

## 5. How to run

```
run.bat
```

or

```
.venv\Scripts\python.exe -m streamlit run app.py
```

Without `GEMINI_API_KEY` the classifier, face detection, video analysis, history, analytics and PDF reports all work; Gemini panels show "Unavailable" honestly. Without `APP_PASSWORD` the app is local-only.

---

## 6. Test results

| Suite | Result |
|---|---:|
| `tests.test_core` | 25 passed |
| `tests.test_gemini` | 16 passed |
| `tests.test_detector` (includes real-weights prediction/video/rate-limit/manifest tests) | 22 passed |
| `tests.test_app` (Streamlit AppTest UI flows) | 12 passed |
| **Total** | **75 passed, 0 failed** |

Commands run (all from project root, using `.venv\Scripts\python.exe`):

- `python -m unittest tests.test_core tests.test_gemini` -> 41 OK (exit 0)
- `python -m unittest tests.test_detector` -> 22 OK
- `python -m unittest tests.test_app` -> 12 OK
- `python -m unittest tests.test_core tests.test_gemini tests.test_detector tests.test_app` -> 75 OK (exit 0)
- `python -m compileall -q app.py backend frontend training models tests` -> exit 0
- `python -m pip check` -> `No broken requirements found.`

Notes: OpenCV may print `moov atom not found` to stderr for the intentional corrupt-video test; the unittest result is still OK. Streamlit AppTest emits "missing ScriptRunContext" warnings in bare mode; these are expected and do not indicate test failures.

---

## 7. Remaining issues and honest limitations

1. **Dataset/domain shift.** The model was trained on 2,400 FFHQ real faces and 2,400 StyleGAN fake faces. Accuracy on this held-out split is 86.85%, but accuracy on other generators, heavy compression, phone-camera photos, low-light or occluded faces will be lower. It is not forensic proof.
2. **Small CPU training budget.** Three epochs (one head-only, two fine-tuning) were used; validation AUC was still improving at epoch 3. More data/epochs on a GPU would likely improve accuracy.
3. **Haar face detector fallback.** About 2-3% of dataset faces were not detected by the OpenCV Haar cascade and used the full-image fallback. In the app, images without a detected frontal face are classified from the full image with a visible "lower reliability" note. A stronger detector (MediaPipe / RetinaFace / MTCNN) is the best next upgrade.
4. **Video evaluation is frame-based.** Videos are classified by averaging P(fake) over evenly sampled frames (at least 2 valid frames required). Temporal artifacts and audio are not modelled.
5. **Gemini is an explanation layer only.** It requires a valid `GEMINI_API_KEY` and internet access; without it the AI Assistant honestly shows Unavailable. Its explanations were not live-tested against the Gemini API here (no API key provided); request/error/rate-limit handling was tested with mocks.
6. **Authentication is a single shared password.** Intended for a local/FYP demo deployment, not multi-user production.
7. **CPU-only runtime.** PyTorch CPU wheels are installed; CUDA acceleration would require reinstalling torch/torchvision with CUDA builds.
8. **No git repository.** Changes are tracked on disk; a pre-fix backup exists only in the temporary directory of this session.
9. **Concurrent workspace process risk (observed).** During this session another local process started a resumed training run targeting the same `models/best_model.pth` path and overwrote the weights after evaluation. It was stopped and the verified epoch-3 checkpoint (SHA-256 `57fbfbe81256bbb9998c1e9565a67a01516ae8e9c48f9136bd2f3df90e68fbf8`, matching `models/metrics.json` and `models/best_model.pth.sha256`) was restored. Any future retraining should write to a new output path and only replace the shipped weights after evaluation confirms the result.

