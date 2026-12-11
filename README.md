# Smart Vision AI

Privacy-conscious video analytics for authorized video data. Phase 1 established the FastAPI service foundation; Phase 2 adds person detection/tracking, and Phase 3 adds appearance-based re-identification within one video session.

## Current capabilities

- FastAPI application with versioned `/api/v1` routes
- SQLite database engine and request-scoped SQLAlchemy sessions
- Database-backed health endpoint at `/api/v1/health`
- Structured application logging and environment-based settings
- Tests for service and database health
- Person detection and within-video track IDs for local video files
- Appearance-based person ID matching when a track disappears and later returns
- Annotated MP4 output, per-detection CSV, and JSON processing summary
- Local candidate-pair review page and annotation metrics utility

Re-ID uses a similarity threshold and rejects ambiguous matches. IDs and appearance embeddings remain in memory for one video run; they are not yet persisted across videos or program restarts. Similarity matching can still make mistakes and needs evaluation against labeled examples.

The earlier single-file Streamlit prototype is preserved under [`legacy/`](legacy/); it is separate from the new API and is not part of the Phase 1 verification.

## Setup (Windows)

Python 3.11 x64 is recommended. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

If the Python launcher reports that no interpreter is installed, create the environment with the interpreter path instead:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
```

Copy `.env.example` to `.env` if you want to override local settings. Keep `.env`, the SQLite database, uploaded video, processed media, and model weights out of version control.

## Process a video (Phase 2)

Install dependencies and run the sample video:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4
```

The first run downloads the YOLO26n detector and pretrained OSNet appearance model. The script selects CUDA when PyTorch reports support and otherwise uses CPU. It writes `processed/mix_reidentified.mp4`, `processed/mix_reidentified_detections.csv`, and `processed/mix_reidentified_summary.json`. See [`scripts/README.md`](scripts/README.md) for matching thresholds, options, and limitations.

To manually review proposed identity pairs, use `scripts/review_reid_candidates.py`; to label every track across the video, use `scripts/annotate_video_tracks.py`. Both pages create local person crops under `processed/`. Evaluate pair annotations with `scripts/evaluate_reid_annotations.py` and full track labels with `scripts/evaluate_track_annotations.py`. Review data is local and ignored by Git.

## Run the API

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

- Service information: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/api/v1/health`
- Interactive API docs: `http://127.0.0.1:8000/docs`

The health endpoint runs `SELECT 1` against SQLite and returns HTTP 503 if the database cannot be reached.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

## Repository map

```text
backend/app/
├── api/                  # Versioned HTTP routes
├── core/                 # Settings and logging
├── database/             # Engine, sessions, ORM base
├── models/                # Database entities (added by feature phase)
├── schemas/               # API response/request validation
├── services/              # Application services
├── vision/
│   ├── detection/
│   ├── tracking/
│   ├── reid/
│   └── face/
└── main.py
legacy/                  # Earlier standalone Streamlit prototype
```

Environment inspection details are in [`docs/environment-report.md`](docs/environment-report.md).

## Privacy and safety

Process only authorized media. Face search will be restricted to explicitly enrolled, authorized profiles; it will not query external identity sources. Similarity scores are candidates for human review, not identity verification. Retention, access controls, and audit logging will be developed with the corresponding feature phases.
