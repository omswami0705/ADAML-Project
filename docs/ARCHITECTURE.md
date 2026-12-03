# Technical architecture

Electron owns the window and makes fixed-purpose health requests to FastAPI over IPv4 loopback. A sandboxed preload exposes two operations through the context bridge. React and Tailwind render a Vite-built workspace loaded from local files. The renderer connects to the loopback WebSocket and reports its status after receiving the connection event. Electron denies window creation and renderer navigation, disables renderer Node integration, and uses a content security policy.

FastAPI validates settings with Pydantic and exposes health and WebSocket status. The future orchestrator will coordinate eight typed asynchronous agents using shared project state. Each future agent will write to a trace sink and emit observable operations. The current writer stores structured events in `workspace/runs/<uuid>/events.jsonl`, snapshots in the corresponding agent directories, and `shared_state.json` at run level. Snapshots are atomically replaced. Event appends are synchronized within one backend process. Structured events cover the Phase 1 logging contract; per-agent text logs can be added with Python Logging once agents execute.

The local inventory service checks only approved tags. Future generation will request allowed Ollama models on demand and release them before local training. User input and datasets stay local except explicit requests to dataset providers. Later execution should sanitize credentials and sensitive records before writing traces, and capture concise decision summaries and tool observations only.

Empty backend directories reserve the database, services, dataset engine, ML engine, and DSPM boundaries. Frontend modules exist where Phase 1 uses them. Zustand and Plotly are deferred until shared workflows or charts need them.
