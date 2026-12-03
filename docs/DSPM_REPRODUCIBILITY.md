# DSPM reproducibility

The version manifest records the master CSV hash, SHA-256 hashes for staged data files, schema and rubric version, seed, provider timestamps, processing settings and the embedding model digest. Equivalent master contents produce the same version identifier. Separate retrievals may return changed public metadata.

OpenML pages and details are cached locally in SQLite. Embedding cache keys include the input text, the retrieval prefix version and the model digest. These caches let you resume a failed run or reuse downloaded metadata without fetching raw datasets. The `--refresh` option renews provider metadata. `--limit`, `--enrich` and `--per-problem` control corpus size. For reproducible re-exports retain the raw JSONL snapshots. Run stages consistently with the same seed and configuration.

The CLI records stage duration, input options, report paths, and outcomes under `workspace/dspm/traces/<run_id>`, with matching records in ADAML's shared run trace. Vector caches and generated reports stay local.
