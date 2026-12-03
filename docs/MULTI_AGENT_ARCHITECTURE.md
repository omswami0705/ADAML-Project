# Multi-agent architecture

Phase 7 connects eight specialized ADAML stages through a local LangGraph StateGraph. Existing engines perform dataset operations, local inference, training and evaluation. The graph exchanges typed state and never runs model-supplied commands. It uses a separate local inspector. Observed status, decisions and artifact references are available through the backend.

LangGraph and its SQLite saver are pinned in the backend requirements. External LangSmith tracing is disabled for graph execution.
