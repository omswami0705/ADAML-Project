# LLM execution tracing

Invocations write sanitized prompt inputs, routing choices, template versions, schemas, response content, validation and repair attempts, selected outputs and measured statistics under `workspace/runs/<run_id>/llm/<invocation_id>/`. Tool traces contain validated requests and tool results. Events also use the shared run JSONL stream.

The LLM layer ignores private Ollama thinking fields. Common credential patterns are redacted. Avoid submitting secrets and raw sensitive records. `ADAML_LLM_TRACE_DAYS` sets visibility for new traces. Run `python -m backend.app.llm --prune-expired` to remove expired managed invocation files and rebuild the report. Shared run summaries and conversation history are stored separately.
