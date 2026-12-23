# AI-Powered Deepfake Detection System (FYP)

Streamlit app that classifies images and videos as **Real** or **Fake** with an EfficientNet-B0 model (PyTorch)
and explains the result with Gemini. The classifier decides; Gemini only explains.

## 1. Run it in VS Code (Windows)

1. Install **Python 3.11 or newer** from python.org (tick *Add python.exe to PATH*) and **VS Code** with the *Python* extension.
2. Unzip, then in VS Code: **File → Open Folder →** `FyP_Project` (the folder that contains `app.py`).
3. Open the terminal (**Terminal → New Terminal**) and run:
   ```
   setup.bat
   ```
   This creates `.venv`, installs everything and creates `.env`. (First install downloads about 300 MB.)
4. Open `.env` and paste your key: `GEMINI_API_KEY=your_key_here` (get one at aistudio.google.com).
5. Start the app:
   ```
   run.bat
   ```
   The browser opens at http://localhost:8501. Stop with `Ctrl+C`.
6. In VS Code press `Ctrl+Shift+P` → *Python: Select Interpreter* → choose `.venv`.
   For debugging use **Run and Debug → "Streamlit: run app.py"**.

macOS / Linux: `bash setup.sh` then `bash run.sh`.

Manual alternative: `python -m venv .venv`, `.venv\Scripts\python.exe -m pip install -r requirements.txt`,
`.venv\Scripts\python.exe -m streamlit run app.py`.

After editing `.env`, stop and restart the app.

## 2. Get real predictions (the app needs trained weights)

Without `models/best_model.pth` every result shows **Unavailable**. That is intentional: the app never fakes a prediction.
Train your own model:

1. Download a labelled face dataset (for example "140k Real and Fake Faces" on Kaggle, or frames from FaceForensics++)
   and arrange it exactly like this (folder names must be `real` and `fake`):
   ```
   dataset/train/real   dataset/train/fake
   dataset/val/real     dataset/val/fake
   dataset/test/real    dataset/test/fake
   ```
2. Train (a GPU is much faster; on CPU start with a few thousand images):
   ```
   .venv\Scripts\python.exe -m training.train --data-dir dataset --epochs 8
   ```
   Out of memory? add `--batch-size 8`. Dataset has full frames, not cropped faces? add `--face-crop`.
3. Evaluate on the untouched test split. This writes `models/metrics.json`, which the Analytics and Model Information pages show:
   ```
   .venv\Scripts\python.exe -m training.evaluate --data-dir dataset
   ```
4. Restart the app. The header should show **Model: Ready**.

Label convention everywhere: `0 = Real`, `1 = Fake`, `sigmoid(logit) = P(fake)`.

## 3. Project layout

```
app.py              entry point            backend/   detector, face, video, database, reports, gemini
frontend/           pages + components     models/    model.py (+ best_model.pth after training)
training/           train, evaluate        data/      SQLite DB + generated PDF reports
```

## 4. Environment variables (.env)

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Enables explanations and the AI assistant |
| `GEMINI_MODEL` | Optional, default `gemini-3.5-flash-lite` |
| `MODEL_PATH` | Optional, default `models/best_model.pth` |

Never commit or share `.env`.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python with *Add to PATH*, reopen the terminal |
| `No matching distribution found for torch==2.6.0+cpu` | Use Python 3.11-3.13 (64-bit); check internet |
| `streamlit` not recognized | Use `run.bat`, or `.venv\Scripts\python.exe -m streamlit run app.py` |
| PowerShell blocks activation | Not needed: the scripts call `.venv\Scripts\python.exe` directly |
| Torch DLL error on Windows | Install the Microsoft Visual C++ Redistributable (x64); the app still starts and shows Model: Unavailable |
| Gemini: Unavailable | `.env` key empty, or app not restarted after editing |
| Model: Unavailable | `models/best_model.pth` missing: see section 2 |
