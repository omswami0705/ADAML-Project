# ADAML

Agent-Driven Development and Automation for Machine Learning is a Windows-first desktop application for building local tabular ML projects. Phase 1 provides the Electron workspace, FastAPI connection, agent interfaces, and trace storage.

## Setup on Windows

Install Python 3.11 and Node.js 22.12 or later in the Node 22 series, with both on PATH. The first setup uses npm and PyPI to install packages and download the Electron runtime. Ollama is optional for running the desktop shell.

From the repository root in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

The startup script builds the renderer, starts FastAPI, waits for its health response, and launches Electron. Closing Electron stops the backend started by the script. The title bar shows REST and WebSocket connectivity separately.

Copy `.env.example` to `.env` to configure the port or workspace. OS environment variables take precedence. The default API is `http://127.0.0.1:8765`, with `GET /health` and `WS /ws`. The WebSocket sends `{"type":"connection_status","status":"connected"}` upon connection. Run the following independently from the root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m backend.app.llm.inventory
```

The inventory command checks the three approved tags through local Ollama. It requires an already running Ollama service and does not load or download models. To run the API on its own, use `.\.venv\Scripts\python.exe -m backend.app.main`. Set `ADAML_PORT` in the Electron launch environment if starting Electron separately on a custom port.

## Repository

- `frontend/electron` and `frontend/src` contain the secure desktop entry point and three-panel renderer.
- `backend/app` contains FastAPI, configuration, state, contracts, tracing, and the model inventory check.
- `backend/tests` verifies REST, WebSocket, and trace behavior.
- `workspace` reserves local datasets, runs, models, and exports.
- `scripts` contains Windows setup and launch commands.
- `docs` contains the [PRD](docs/PRD.md), [architecture](docs/ARCHITECTURE.md), [agent contracts](docs/AGENT_CONTRACTS.md), [DSPM design](docs/DSPM_DESIGN.md), and [roadmap](docs/DEVELOPMENT_ROADMAP.md).

The Phase 1 panels are empty states. Conversation execution, upload and preview, agent scheduling, discovery, scoring, and local ML training are planned capabilities.
