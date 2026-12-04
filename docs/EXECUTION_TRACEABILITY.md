# Execution traceability

Phase 8 indexes the existing JSONL workflow events into local SQLite incrementally. Each run has its own ordered sequence and stable event IDs. Known execution IDs link later events to the first event for that attempt. The browser reads a sanitized view. Existing Phase 7 JSONL remains the source of truth. Indexing a completed run is idempotent.

The database duplicates compact event metadata for querying. It does not copy raw datasets or trained models. Individual evidence reads have a size limit. The workflow snapshot exposes database and source-log sizes and inspection-read timing. Runtime traces also record input trace setup time per stage. These measurements do not isolate every tracing cost.
