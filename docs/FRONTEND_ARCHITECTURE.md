# Frontend architecture

Electron main owns local HTTP requests. The sandboxed React renderer calls the named preload operations. The workspace and navigation coordinate the current run, while the activity panel consumes the persisted inspection snapshot. Vite produces the renderer bundle.
