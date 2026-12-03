# Local Ollama intelligence layer

ADAML uses a local Ollama SDK client for bounded tabular ML language tasks. The LLM layer includes model inventory, deterministic routing, typed outputs, safe code previews, tool requests, project context and inspectable traces. Specialized agents and orchestration can call the services later.

Requirements extraction distinguishes explicit statements, assumptions and questions. A deterministic validator checks task, target, dataset availability and metric compatibility. Clarification asks only unresolved keys. Recommendations are checked against the existing ML registry and remain advisory. DSPM factor selection is checked against actual signed contributions. The response carries the supplied score, contribution values and ranking as separate evidence.

The model report is available at `workspace/llm/reports/Local_LLM_Integration_Report.html`. Generate it with `python -m backend.app.llm`.
