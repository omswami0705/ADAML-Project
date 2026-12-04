# Artifact lineage

Registered output snapshots have deterministic run-scoped IDs. Lineage associates each output with its producing execution and later recorded reads. Approved evaluation and training JSON files are referenced from their worker run. The inspection API resolves only registered evidence below managed directories. It exposes report data and metadata, while CSV contents and serialized model files stay outside inspection.
