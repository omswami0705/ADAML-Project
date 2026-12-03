# Local LLM API

Open the local FastAPI `/docs` page for request schemas. Routes are under `/api/llm`.

- `GET /status`, `/models`, `/models/loaded`, and `/models/{tag}/info` inspect runtime availability.
- `POST /requirements/analyze`, `/requirements/classify`, `/requirements/validate`, `/clarification/generate`, `/models/recommend`, `/evaluation/explain` and `/dspm/explain` provide typed intelligence.
- `POST /code/generate`, `/code/debug`, `/code/validate`, and `/embeddings/similarity` expose code previews and measured cosine evidence.
- `POST /jobs/{task}` starts background generation. Poll or cancel at `/jobs/{id}` and `/jobs/{id}/cancel`. Subscribe to `/ws?llm_invocation_id=<uuid>` for progress. `POST /stream` returns JSON lines with visible chunks of a plain explanation.
- `GET /tools` lists approved actions. `POST /tools/execute` invokes one action. `POST /confirmations/{id}` records a user decision.
- `GET /traces/{id}`, `/statistics`, `/visualizations`, `/conversations/{id}` and `/inspector` inspect managed local evidence.
