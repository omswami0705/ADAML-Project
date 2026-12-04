# Release requirements traceability matrix

The rows group the Phase 12 acceptance areas. Verified coverage for this grouped matrix is 12/18. This is not a percentage of every individual instruction in the brief.

| ID | Requirement | Priority | Source | Evidence | Status |
|---|---|---|---|---|---|
| R1 | Startup | Critical | `frontend/electron/backend.cjs` | desktop replay | Implemented and verified |
| R2 | Eight agents and handoffs | Critical | `backend/app/agents/workflow_agents.py` | recorded discovery and workflow suite | Implemented and verified |
| R3 | CSV upload and validation | Critical | `backend/app/api/datasets.py` | Phase 10 Windows task runs | Implemented and verified |
| R4 | Live OpenML acquisition | Critical | `backend/app/dataset_engine/engine.py` | recorded Iris discovery | Implemented and verified |
| R5 | Primary live binary discovery | Critical | `frontend/src/panels/Activity.tsx` | Live OpenML churn, local training and verified standalone predictions | Implemented and verified |
| R6 | DSPM independently reviewed labels | Critical | `backend/app/dspm/model_registry.py` | dataset_statistics.json reports pending labels | Blocked |
| R7 | DSPM experimental calculation and SHAP | Critical | `backend/app/dspm/model_explain.py` | Iris signed contributions and additivity | Implemented and verified |
| R8 | All four local task types | Critical | `backend/app/ml_engine/engine.py` | Phase 10 real desktop scenarios | Implemented and verified |
| R9 | Standalone export and prediction agreement | Critical | `backend/app/project_export.py` | Phase 11 extracted runs | Implemented and verified |
| R10 | Desktop panels and inspector | Major | `frontend/src/panels/Activity.tsx` | final Electron screenshots | Implemented and verified |
| R11 | Full graph coverage | Major | `frontend/src/panels/RecordedChart.tsx` | signed bars and evaluation charts observed; waterfall missing | Partially implemented |
| R12 | Checkpoint restoration | Critical | `backend/app/orchestrator/manager.py` | actual Windows Electron closure and controlled owned backend restart during active fits | Implemented and verified |
| R13 | Desktop cancellation during active fit | Major | `frontend/src/panels/Conversation.tsx` | backend tests only | Implemented but unverified |
| R14 | Kaggle discovery | Major | `backend/app/dataset_engine/engine.py` | credentials unavailable | Blocked |
| R15 | Resource benchmarks | Major | `frontend/electron/integration.cjs` | startup and process sample only | Partially implemented |
| R16 | Security controls | Critical | `frontend/electron/main.cjs` | origin checks, run isolation and bounded export tests | Implemented and verified |
| R17 | Faculty replay and material | Major | `docs/faculty/PROJECT_OVERVIEW.md` | final Electron replay and scripts | Implemented and verified |
| R18 | Export cancellation and cleanup | Major | `backend/app/api/exports.py` | completed export API only | Partially implemented |
