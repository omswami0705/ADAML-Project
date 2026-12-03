# Tool invocation

A tool request supplies a fixed tool name and Pydantic-validated arguments. The registry covers provider search, dataset metadata, features, validation, profiling, suggestions, selection, acquisition, synthetic data, CPU training, evaluation and managed DSPM inference. Tools use existing local services and workspace-relative path checks.

Side-effecting operations request a separate user decision. An approval binds to the exact validated call, expires after ten minutes, and can be used once. A model response cannot approve the call. Each request invokes at most one registered function and produces a trace.
