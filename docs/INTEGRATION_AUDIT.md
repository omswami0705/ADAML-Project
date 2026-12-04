# Phase 10 integration audit

This is the baseline at commit 4fe735a. The desktop smoke test from Phase 9 covered saved Iris evidence, CSV preview and IPC validation. All other observations below come from code inspection.

| Component | Renderer and backend contract | Baseline status | Required correction and verification |
|---|---|---|---|
| Startup | Electron health polling uses GET /health and expects service and status strings | Partially integrated | Add compatible connection detection, owned process startup, readiness, and failure recovery. Verify with no prestarted server. |
| Projects | History calls GET /api/workflows. POST /api/workflows/start accepts Input and returns backend project and run UUIDs | Partially integrated | New Project resets the UI. Verify persisted prompt and project/run isolation. |
| Conversation | Composer renders the saved prompt, requirement title and pending decision from the inspection snapshot | Partially integrated | Restore recorded interaction messages and show backend evidence. Workflow and standalone LLM streaming are separate contracts. |
| LangGraph | Interaction POST accepts Answer at a URL containing both run and interaction UUIDs | Partially integrated | Exercise real clarification and training approvals. Verify stale responses and restart. |
| WebSockets | GET /ws with inspection_run_id and after returns inspection.event and inspection.status | Partially integrated | Validate run and sequence, reconcile gaps and recover without starting a second run. |
| Dataset upload | POST /api/datasets/upload takes raw CSV and returns DatasetRecord. Profile returns bounded JSON | Partially integrated | The renderer currently reads the complete file. Move user-selected file handling to Electron and keep compatibility checks in FastAPI. |
| Dataset acquisition | Dataset agent records the acquired dataset UUID. GET /api/datasets/{id}/profile exposes its statistics | Broken | Section 3 ignores the acquired UUID and only shows manual upload state. Load the active run's acquired dataset. |
| Discovery and DSPM | Dataset agent selects compatible candidates and records DSPM prediction or a preliminary baseline | Partially integrated | Inspect readiness and explicit experimental opt-in. Compare stored prediction and contribution evidence. |
| Ollama | GET /api/llm/status returns approved installed and loaded model inventory | Partially integrated | Surface optional dependency failure without blocking startup. |
| Training and evaluation | Standalone ML API exposes JobState and Result. Workflow snapshots expose saved training reports | Partially integrated | Use real training status and evidence. Verify cancellation and real local fits. |
| Developer Console and Faculty | Inspection endpoints return snapshots, replay, artifacts and existing reports | Partially integrated | Verify reopening a completed run and keep replay read-only. |
| Security | Sandboxed renderer, fixed loopback IPC, UUID guards, origin checks and managed backend paths | Partially integrated | Preserve these controls while adding local process management and file selection. |
| Remaining REST families | ML, datasets, DSPM, model registry, LLM, workflows, and inspection routes are registered in FastAPI OpenAPI | Unverified | Export the OpenAPI operation inventory and verify contracts used by the desktop. |

Current tests cover individual APIs, local ML, observability, and selected renderer behavior. Driver-level tests must distinguish actual provider and model availability from deterministic fixtures.
