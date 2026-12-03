# DSPM model API

The FastAPI backend serves the API on the local loopback host. Open `http://127.0.0.1:8765/docs` for typed request schemas and `/api/dspm/inspector` to use the generated faculty HTML with a live recommendation form.

- Training routes are `GET /api/dspm/training/readiness`, `POST /api/dspm/train`, and status and cancellation under `/api/dspm/training/{run_id}`. Status is observable with `/ws?dspm_run_id=<uuid>`. Cancellation is cooperative between fits.
- Registry and metrics routes are `/api/dspm/models`, `/models/active`, `/models/{id}/metadata`, explicit activation under `/models/{id}/activate`, and `/evaluation`, `/evaluation/comparison`, and `/evaluation/ranking`. Metrics and global explanations accept `model_id` to inspect inactive versions.
- Inference routes are `POST /api/dspm/predict`, `/rank`, and `/explain/prediction`, `/explain/comparison`, and `/explain/sensitivity`. `GET /explain/global` provides importance. The rank response includes a trace run ID for replay.
- Read model charts at `/api/dspm/visualizations/models/{model_id}` and run trace evidence at `/api/dspm/traces/{run_id}`.
