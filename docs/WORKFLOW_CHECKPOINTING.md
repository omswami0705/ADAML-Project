# Workflow checkpoints

The workflow UUID is the stable LangGraph thread ID. SQLite stores checkpoints and interaction interrupts under the local workspace. Restart the backend and submit the pending decision to the same run ID, or resume an interrupted background run. The worker uses deterministic per-attempt job IDs so a replay can reconnect to a persisted training job. The dataset engine reuses acquired files when possible. Synthetic acquisition retains a local reuse pointer after generation.

A restart during an external side effect can still leave a partial artifact. Inspect the preceding events before starting another action.
