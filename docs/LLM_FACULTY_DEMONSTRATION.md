# Local LLM faculty demonstration

Start the local backend and inspect `/api/llm/status`. Submit a churn requirement and look at the structured task and unresolved questions. Request a short classifier fitting function and inspect the static validation report. The returned code is a preview.

Generate the report with `python -m backend.app.llm`. Open the HTML in `workspace/llm/reports` or use `/api/llm/inspector` on the local backend. Choose a real invocation to inspect routing, prompts, validation, timing and results. Chart figures are generated from observed traces and dimensions that Ollama reported. Chart JSON is in `workspace/llm/visualization_json`.
