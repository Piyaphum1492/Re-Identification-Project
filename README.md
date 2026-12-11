# Smart Vision AI

Privacy-conscious video analytics foundation for authorized video and image data. The project is being developed in phases; current scope is the FastAPI service foundation, SQLite connectivity, and API health checks.

## Phase 1 status

- FastAPI application with versioned `/api/v1` routes
- SQLite database engine and request-scoped SQLAlchemy sessions
- Database-backed health endpoint at `/api/v1/health`
- Structured application logging and environment-based settings
- Tests for service and database health
- Detection, tracking, Re-ID, face, and frontend packages scaffolded for later phases

No person detection, tracking, Re-ID, face recognition, or frontend features are claimed as implemented yet.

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
