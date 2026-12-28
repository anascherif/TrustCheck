# Running TrustCheck locally

Requirements: **Python 3.11 or 3.12**, and **Node.js 20+** if you want to build the web UI.
All API keys are optional (see `.env.example`); axes without a configured provider are
reported as unavailable instead of failing.

## Windows (PowerShell)

The helper script creates `.venv`, installs CPU-only PyTorch plus all requirements,
creates `.env` from `.env.example` on first run, and starts the server:

```powershell
.\run.ps1 -Frontend        # first run: install everything and build the UI
.\run.ps1 -SkipInstall     # later runs: just start the server
```

Other switches: `-Dev` (test/lint tools), `-Slim` (API only, no PyTorch/librosa),
`-Port 8080`, `-NoReload`, `-RecreateVenv`, `-InstallExtras` (optional pyannote/resemblyzer).
If PowerShell refuses to run scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The script picks the next free port (8001, 8080, ...) when 8000 is taken or reserved by
Windows (the `WinError 10013` error). The URLs it prints are the ones to use.

<details>
<summary>Manual steps (what the script does)</summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "torch>=2.13,<3" "torchvision>=0.28,<1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
Copy-Item .env.example .env          # then add your keys

cd frontend; npm ci; npm run build; cd ..   # builds frontend\out (served at /ui/)

python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
</details>

## macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
make install          # CPU-only torch + requirements.txt   (make install-dev for tooling)
cp .env.example .env  # add keys (optional)
make frontend         # builds frontend/out
make dev              # http://127.0.0.1:8000
```

Without make: `python app.py` starts the API on 127.0.0.1:8000 with reload off
(set `HOST`, `PORT` or `RELOAD=1` to change that).

`make help` lists every target (test, lint, format, audit, docker, smoke, ...).

## Docker

```bash
cp .env.example .env
docker compose up --build        # http://localhost:8000/ui/
```

Downloaded model weights are kept in the `hf-cache` volume. To build only the API without
the ML stack: `docker build --build-arg INSTALL_ML=false -t trustcheck:slim .`

## Checking that it works

| URL | What |
| --- | --- |
| `http://127.0.0.1:8000/ui/` | Web UI (needs `frontend/out`) |
| `http://127.0.0.1:8000/docs` | Interactive API docs |
| `http://127.0.0.1:8000/health` | Liveness probe |
| `http://127.0.0.1:8000/status` | Provider / storage status |

```bash
python scripts/check_env.py        # which keys are SET / MISSING (values never printed)
python scripts/smoke_api.py        # end-to-end checks against the running server
python scripts/smoke_api.py --base-url http://127.0.0.1:8001 --only health image
```

Quick manual upload (PowerShell 7 / curl.exe also works on Windows 10+):

```bash
curl -F "image=@path/to/photo.jpg" -F "claim=test" -F "fast=true" http://127.0.0.1:8000/analyze/image
```

## Running the tests

```bash
make install-dev
make test            # unit tests with coverage
make lint            # ruff check + format check
```

## GPU (optional)

Replace the CPU index with the CUDA build that matches your driver
(see https://pytorch.org/get-started/locally/) before installing `requirements.txt`.
