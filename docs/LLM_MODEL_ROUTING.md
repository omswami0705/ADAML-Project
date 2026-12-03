# Model routing

Qwen 3 handles requirement parsing, classification, clarification, advisory model recommendations and explanation evidence selection. Qwen Coder handles one-file generation and repair. Nomic handles embeddings using the existing Phase 4 implementation. Use the deterministic DSPM and ML engines for scoring and model training.

Routing maps the requested task to its approved tag and records the actual choice and reason. An unavailable task model returns a structured error. No remote provider is configured.
