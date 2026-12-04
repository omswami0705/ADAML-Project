# SECURITY REPORT

The renderer is sandboxed, IPC operations are allowlisted, and the backend binds to loopback. Export checks managed paths and defaults to excluding dataset bytes. Local processes share the loopback security boundary. Review trusted archive provenance before loading any Joblib artifact.
