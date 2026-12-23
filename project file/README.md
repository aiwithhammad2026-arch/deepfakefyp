# AI-Powered Deepfake Detection System

Final Year Project — a Streamlit-based platform that classifies images and videos as **Real** or **Fake** using an EfficientNetB0 model, and explains results using the Gemini API.

> Status: documentation scaffold. Items marked `TO VERIFY` must be checked against the real project files before being treated as fact.

---

## 1. Overview

| Item | Detail |
|---|---|
| Purpose | Detect deepfake images and videos and explain the result in plain language |
| Classifier | EfficientNetB0 (model file path: `TO VERIFY`) |
| Explanations | Gemini API (explains the classifier output; does **not** decide authenticity) |
| Frontend | Streamlit + custom CSS, Plotly charts |
| Media processing | OpenCV |
| Storage | SQLite (prediction history) |
| Developer | Hammad |

## 2. Core Principles

1. The **classifier** makes the prediction. Gemini only **explains** it.
2. A model prediction is **not** confirmed forensic evidence. The UI must say so.
3. Every statistic shown comes from real data (SQLite or real evaluation files). No fake numbers.
4. A video is never called authentic from a single frame. Use frame aggregation.
5. API keys live in environment variables only. Never in code, never shown in the UI.
6. If a feature is not ready, label it **Unavailable**. Do not fake it.

## 3. Pages

| # | Page | Purpose |
|---|---|---|
| 1 | Overview | Real stats, recent analyses, system status |
| 2 | Image Detection | Upload, analyze, confidence, face preview, Gemini explanation, report |
| 3 | Video Detection | Upload, metadata, frame previews, frame-level and overall result |
| 4 | Detection Results | Full result detail, technical summary, PDF |
| 5 | Analysis History | Search, filters, pagination, delete with confirmation |
| 6 | Analytics | Distributions, trends, real evaluation metrics only |
| 7 | AI Assistant | Gemini chat about results and deepfake tech |
| 8 | Model Information | Architecture, preprocessing, dataset, limitations |
| 9 | Reports | List, preview, download PDF reports |
| 10 | Settings | Theme, API status, DB info, clear history |
| 11 | About | Objectives, architecture, workflow, limitations |

## 4. Setup

> Exact commands depend on the real project. Confirm each item below.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt     # TO VERIFY: file exists

# 3. Configure environment
cp .env.example .env                # TO VERIFY: file exists
# Set GEMINI_API_KEY in .env        # TO VERIFY: variable name

# 4. Run
streamlit run app.py                # TO VERIFY: real entry file
```

## 5. Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | For AI explanations and assistant | Gemini API key (name `TO VERIFY`) |

## 6. Proposed Folder Structure

```
project-root/
├── app.py                      # entry point (TO VERIFY)
├── requirements.txt
├── .env.example
├── .gitignore                  # must include .env
├── README.md
├── docs/
│   ├── DEVELOPMENT_PLAN.md
│   ├── DESIGN_SYSTEM.md
│   └── AI_DEV_INSTRUCTIONS.md
├── frontend/
│   ├── pages/                  # one file per page
│   ├── components/             # sidebar, header, cards, upload, tables
│   ├── styles/                 # theme.css (CSS variables, dark + light)
│   └── state.py                # session state helpers
├── backend/
│   ├── detector.py             # model load and predict
│   ├── face.py                 # face detection
│   ├── video.py                # frame sampling and aggregation
│   ├── gemini_service.py       # Gemini calls and error handling
│   ├── reports.py              # PDF generation
│   └── database.py             # SQLite access, no UI code
├── models/                     # model weights, config, metrics.json
└── data/                       # SQLite DB, saved reports
```

Existing files must be inspected before anything is moved or renamed.

## 7. Known Limitations (to expand after inspection)

- Predictions depend on training data and may fail on unseen manipulation types.
- Low quality, heavy compression or images without a detectable face reduce reliability.
- A prediction is a probability, not proof.

## 8. License / Academic Note

Final Year Project. Add university, supervisor and year here.
