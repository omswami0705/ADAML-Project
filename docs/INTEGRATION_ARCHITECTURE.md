# Integration architecture

Electron owns local process supervision, fixed-purpose IPC requests and file streaming. The renderer displays persisted LangGraph checkpoints and inspection events. The FastAPI process manages local datasets, Ollama routing, DSPM artifacts and one bounded ML worker.
