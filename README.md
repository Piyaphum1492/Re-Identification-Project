# Smart Vision AI

Privacy-conscious video analytics for authorized video data. Phase 1 established the FastAPI service foundation; Phase 2 adds person detection and within-video tracking with YOLO and ByteTrack.

## Current capabilities

- FastAPI application with versioned `/api/v1` routes
- SQLite database engine and request-scoped SQLAlchemy sessions
- Database-backed health endpoint at `/api/v1/health`
- Structured application logging and environment-based settings
- Tests for service and database health
- Person detection and within-video track IDs for local video files
- Annotated MP4 output, per-detection CSV, and JSON processing summary

Long-term person Re-ID across lost tracks, separate videos, or cameras is not implemented yet. A ByteTrack ID can change after a track is lost.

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

The first run downloads the pretrained YOLO26n model. The script selects CUDA when available and otherwise uses CPU. It writes `processed/mix_tracked.mp4`, `processed/mix_detections.csv`, and `processed/mix_summary.json`. See [`scripts/README.md`](scripts/README.md) for options and output details.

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
