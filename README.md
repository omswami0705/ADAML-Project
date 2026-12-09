# ADAML

Agent-Driven Development and Automation for Machine Learning is a Windows-first desktop application for building local tabular ML projects. The Electron workspace and agent interfaces are backed by FastAPI and an independent local ML engine.

## Setup on Windows

Install Python 3.11 and Node.js 22.12 or later in the Node 22 series, with both on PATH. The first setup uses npm and PyPI to install packages and download the Electron runtime. Ollama is optional for running the desktop shell.

From the repository root in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

The startup script builds the renderer and launches Electron. Electron connects to a compatible loopback FastAPI instance or starts one using the project virtual environment. Closing Electron stops the process it started. Use the startup screen to retry a failed launch and inspect technical logs. The bottom status bar shows REST and WebSocket connectivity.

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

Use **New project**, then enter a goal in **Conversation**. Upload a CSV in **Dataset workspace**, or enable public dataset search in **Settings**. Confirm the problem type and target in **Live agent activity**, review the dataset or choose a recommendation, and approve preprocessing and CPU training. Open **History** to restore a project, **Developer Console** to inspect evidence or replay a run, and **Faculty mode** to present recorded results.

Start Ollama for local intelligence. The approved tags are `qwen3:1.7b`, `qwen2.5-coder:3b`, and `nomic-embed-text:latest`. Check them with `ollama list`. ADAML reports missing optional services and leaves model installation to the developer. OpenML supports public discovery without credentials. Kaggle uses standard local credentials. Configure it only if needed. When the local DSPM registry has only experimental models, enable the explicit experimental option in Settings to use one for discovery.

See the [integration guide](docs/INTEGRATION_ARCHITECTURE.md), [desktop test guide](docs/END_TO_END_TESTING.md), and [troubleshooting](docs/INTEGRATION_TROUBLESHOOTING.md).

## Run the ML engine independently

Place a CSV in `workspace/datasets` and create a JSON request file with `dataset` (relative to the current directory for the CLI), `problem_type`, and `target` for supervised tasks.

```powershell
.\.venv\Scripts\python.exe -m backend.app.ml_engine validate workspace/datasets/request.json
.\.venv\Scripts\python.exe -m backend.app.ml_engine train workspace/datasets/request.json
.\.venv\Scripts\python.exe -m pytest -q -s
```

See the [engine guide](docs/ML_ENGINE.md), [algorithm registry](docs/SUPPORTED_ALGORITHMS.md), [preprocessing guide](docs/PREPROCESSING.md), and [ML API reference](docs/ML_API_REFERENCE.md) for request examples, reports and resource settings.

## Test the dataset engine

Run the Windows launcher, then upload a CSV from Dataset Workspace or send a CSV to the Dataset API. The backend exposes provider status and the discovery, selection, and download endpoints. OpenML needs no credentials for public datasets. Configure Kaggle only if you need its provider. Set `ADAML_DATASET_MAX_FILE_MB` and `ADAML_DATASET_CACHE_SECONDS` in `.env` to change backend limits.

```powershell
..venv\Scripts\python.exe -m pytest -q backend/tests/test_dataset_engine.py
```

See the [dataset engine guide](docs/DATASET_ENGINE.md), [provider setup](docs/DATASET_PROVIDERS.md), and [Dataset API reference](docs/DATASET_API_REFERENCE.md).

## Prepare and inspect DSPM data

With the Phase 4 dependencies installed, start local Ollama if you want to compute new embeddings. Use the already installed `nomic-embed-text:latest` tag. Run:

```powershell
.\.venv\Scripts\python.exe -m backend.app.dspm prepare
Invoke-Item .\workspace\dspm\reports\DSPM_Data_Preparation_Report.html
.\.venv\Scripts\python.exe -m pytest -q backend/tests/test_dspm.py
```

The preparation command writes label worksheets under `workspace/dspm/annotations`. See the [dataset guide](docs/DSPM_TRAINING_DATASET.md), [review rubric](docs/DSPM_LABELING_GUIDELINES.md), and [faculty demo](docs/DSPM_FACULTY_DEMONSTRATION.md).

## Train and inspect DSPM models

```powershell
.\.venv\Scripts\python.exe -m backend.app.dspm.model_cli readiness
.\.venv\Scripts\python.exe -m backend.app.dspm.model_cli train --optimize
# Explicit experiment when independent annotations are unavailable:
.\.venv\Scripts\python.exe -m backend.app.dspm.model_cli train --mode rule-proxy --optimize --trials 8
.\.venv\Scripts\python.exe -m backend.app.dspm.model_cli demo --model-id <model-uuid> --allow-experimental
Invoke-Item .\workspace\dspm\reports\DSPM_Model_Training_and_Explainability_Report.html
```

`evaluate`, `graphs`, and `report` regenerate or inspect the corresponding local evidence for a model UUID. Rerun training after importing independent labels and rebuilding the Phase 4 split manifest. See the [training guide](docs/DSPM_MODEL_TRAINING.md), [SHAP guide](docs/DSPM_SHAP_GUIDE.md), and [model API reference](docs/DSPM_API_REFERENCE.md).

## Use local Ollama intelligence

Start Ollama, verify the approved tags with `ollama list`, and start ADAML. Use the configured loopback port to call typed endpoints.

```powershell
$llm = 'http://127.0.0.1:8765/api/llm'
$body = @{prompt='I want to predict customer churn using a CSV dataset.'} | ConvertTo-Json
Invoke-RestMethod "$llm/requirements/analyze" -Method Post -ContentType application/json -Body $body
$code = @{prompt='Write a function that fits LogisticRegression on X and y.'; context=@{filename='train.py'}} | ConvertTo-Json
Invoke-RestMethod "$llm/code/generate" -Method Post -ContentType application/json -Body $code
.\.venv\Scripts\python.exe -m pytest -q backend/tests/test_local_llm.py
.\.venv\Scripts\python.exe -m backend.app.llm
Invoke-Item .\workspace\llm\reports\Local_LLM_Integration_Report.html
```

See the [Ollama configuration](docs/OLLAMA_CONFIGURATION.md) and [local LLM API reference](docs/LLM_API_REFERENCE.md) for troubleshooting, model tags and inspector access.

## Run an agent workflow

Start ADAML and open the backend's `/docs` page. Upload a CSV with `POST /api/datasets/upload`, then start a run with `POST /api/workflows/start` using the returned dataset UUID. Or enable `search` to request provider candidates. Poll the run and respond to each pending interaction. Open `/api/workflows/{run_id}/inspector` for the faculty report.

```powershell
.\.venv\Scripts\python.exe -m pytest -q backend/tests/test_workflows.py
```

See the [workflow API reference](docs/WORKFLOW_API_REFERENCE.md) and [faculty demo](docs/MULTI_AGENT_FACULTY_DEMONSTRATION.md).

## Inspect workflow evidence

Open **Developer Console** from the desktop top bar, select a workflow, and inspect agent attempts, handoffs, lineage, state changes, and replay. To generate the faculty report and chart files, open `/api/inspection/runs/{run_id}/faculty` on the local backend.

See the [Developer Console guide](docs/DEVELOPER_CONSOLE.md), [inspection API reference](docs/OBSERVABILITY_API_REFERENCE.md), and [faculty walkthrough](docs/FACULTY_DEMONSTRATION_GUIDE.md).

## Export a standalone ML project

Open a completed run and find **Standalone project export** in Live agent activity. Choose the optional files, then select **Generate ZIP**. Inspect generated text under **Generated files**, or use **Save ZIP** to choose a local destination. Uploaded CSV bytes are excluded by default. For provider data, the backend applies a conservative redistribution policy and retains source and license information.

Extract the ZIP and open generated_project in VS Code. Create a Python 3.11 environment and install requirements.txt. Run python main.py evaluate for the original evaluation, python main.py predict --csv input.csv for predictions, or python main.py train --csv original.csv for retraining. If you included local deployment, start python -m uvicorn deployment:app --host 127.0.0.1. Load Joblib files only from exports you trust.

See the [exported project guide](docs/EXPORTED_PROJECT_USER_GUIDE.md) and [validation guide](docs/PROJECT_VALIDATION.md).

## Final release verification

Run scripts/check_dependencies.ps1 for a Windows environment check and scripts/run_tests.ps1 for the backend and frontend test suites and production build. See the [release checklist](docs/RELEASE_CHECKLIST.md), [requirements matrix](docs/REQUIREMENTS_TRACEABILITY_MATRIX.md), and [faculty walkthrough](docs/faculty/FIVE_MINUTE_DEMO_SCRIPT.md). The recorded OpenML Iris faculty run is 9ec31d3d-c191-4bf3-97f1-7c77bc367aea. The selected DSPM uses proxy labels and is experimental.

## Where to edit what

| To change | Open |
|---|---|
| Guided steps and screen layout | [GuidedWorkspace.tsx](frontend/src/panels/GuidedWorkspace.tsx) |
| Progress, confirmations and dataset recommendations | [Activity.tsx](frontend/src/panels/Activity.tsx) |
| CSV upload and preview | [DatasetWorkspace.tsx](frontend/src/panels/DatasetWorkspace.tsx) |
| Target detection and training approvals | [workflow_agents.py](backend/app/agents/workflow_agents.py) |
| Dataset suitability features and explanations | [features.py](backend/app/dspm/features.py) and [model_explain.py](backend/app/dspm/model_explain.py) |
| ZIP contents | [project_export.py](backend/app/project_export.py) |

Saved datasets, models and reports live in workspace/. Start the desktop with scripts/start.ps1.

## Pipeline assessment

New training runs record the candidate configurations, development-fold scores, baseline comparisons, and why the selected pipeline ranked first. Open Developer Console → Training and evaluation to inspect the results. See the [EPEOF guide](docs/EPEOF.md) for the scoring policy and validation scope.
