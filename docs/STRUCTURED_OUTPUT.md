# Structured output

ADAML passes a Pydantic JSON schema to the Ollama SDK and parses the completed JSON with strict unexpected-field checks. Extra deterministic checks apply to algorithm IDs, clarification keys, numerical evidence, contribution signs and generated code. At most two repair passes follow invalid output.

Metric and score values stay in the structured evidence. For DSPM, Qwen selects real signed factor IDs and ADAML renders the explanation from verified observations. Output can remain unavailable when a small model cannot satisfy the schema.
