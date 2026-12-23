# Development Plan

Work in stages. Finish and confirm each stage before starting the next. Do not delete or overwrite working code.

## Stage 1 — Inspect and Report (no code changes)

Inspect: all `.md` files, skill files, configs, `.py` files, requirements, env examples, frontend, backend, DB, model files, startup scripts.

Produce a report with:
1. Project overview
2. Files and folders
3. Documentation and skill files
4. Current tech stack
5. Existing features
6. Missing features
7. Problems and risks (confirmed vs possible, kept separate)
8. Gemini integration status
9. Model integration status
10. Recommended frontend architecture
11. Recommended backend improvements
12. Startup instructions (from real files)
13. Roadmap
14. Final recommendations

Checkpoint: wait for approval.

## Stage 2 — Design System and Shell

- [ ] `theme.css` with CSS variables for dark and light
- [ ] Theme switch via session state
- [ ] Sidebar: logo, 11 nav items, active indicator, consistent icons
- [ ] Top header: page title and system status
- [ ] Shared components: card, metric tile, button, badge, empty state, error state, loader

## Stage 3 — Pages (build order)

1. Image Detection (core flow, proves the backend connection)
2. Detection Results
3. Analysis History (SQLite)
4. Overview (needs real data from steps 1 to 3)
5. Video Detection
6. Reports (PDF)
7. AI Assistant
8. Analytics
9. Model Information
10. Settings
11. About

## Stage 4 — Backend Connection

- [ ] Detector wrapper with clear input and output contract
- [ ] Face detection fallback when no face is found
- [ ] Video: frame sampling plus a validated aggregation method (document the method used)
- [ ] Gemini service: prompt takes classifier output as input, friendly error handling
- [ ] SQLite schema and a database module separate from UI
- [ ] PDF report generation

## Stage 5 — Responsive and Interaction Polish

- [ ] Desktop, laptop, tablet, mobile checks
- [ ] Tables scroll or collapse on small screens
- [ ] Loading, empty and error states on every page
- [ ] Input validation (file type, size, corrupted files)

## Stage 6 — Testing

- [ ] Every navigation route
- [ ] Image upload: valid, invalid type, no face, corrupted
- [ ] Video upload: valid, unsupported, very short, very long
- [ ] Gemini: success, missing key, network error, rate limit
- [ ] Database: insert, search, filter, paginate, delete
- [ ] PDF: generate and open
- [ ] Dark and light themes
- [ ] Terminal free of Python errors
- [ ] Record real results only. Never claim "error-free" without testing.

## Open Questions (answer after Stage 1)

- Is there a real evaluation file (`metrics.json`, notebook output) for the Analytics page?
- Which video frame aggregation is acceptable for the report (for example mean probability plus a minimum fake-frame ratio)?
- Which video formats does the current backend actually decode?
