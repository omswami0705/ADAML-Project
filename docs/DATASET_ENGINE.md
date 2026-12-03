# Dataset engine

ADAML Phase 3 turns uploaded or explicitly selected datasets into managed CSVs for local machine learning. The API uses the same loader, validator, profiler, limits, and problem types as the ML engine. Providers and their response normalization live in `providers.py`. Search and preliminary compatibility rules live in `discovery.py`. `engine.py` coordinates the workflow, and `storage.py` owns bounded file handling and the SQLite cache.

## Upload workflow

Open ADAML, choose a CSV in Dataset Workspace, then review its preview, types, and validation. Choose a task and, for a supervised task, a target column. Confirm the dataset to mark it ready if validation passes. The desktop activity panel shows recorded validation events.

The upload creates a UUID and stores the original bytes at `workspace/datasets/<id>/dataset.csv` alongside metadata, source provenance, a validation report and a bounded profile. The record includes a SHA-256 digest and the existing dataset ID when a duplicate upload is detected. Each upload is independently identifiable.

## Discovery workflow

Submit structured requirements to `POST /api/datasets/search`. Poll the job or subscribe to the dataset run through WebSocket. The engine generates up to three different queries, searches both providers, enriches a bounded subset of records, removes duplicates, and returns up to ten shortlisted candidates. Candidates show observed matches, reasons and unknowns. Selection requires explicit terms review. Downloading only occurs after selection, and the resulting CSV requires confirmation before it is marked ready.

The `relative_path` on a ready record can be supplied as the `dataset` in the ML API. Use the same confirmed task and target. The dataset API records readiness for clients. The standalone ML API still supports legacy CSV paths and independently validates every training request.

## Cache and traces

SQLite lives in managed dataset storage. Search results expire after an hour by default and can be refreshed explicitly. Acquired files are reused while the managed CSV remains present, and hashes detect byte-identical content. Existing CSVs outside UUID-managed directories are excluded from dataset listing and deletion. Job state and discovery results are persisted locally. Operations interrupted by server shutdown must be started again.

Global events use the Phase 1 `events.jsonl` contract. Dataset-specific snapshots record requirements, query variants, provider outcomes, candidate metadata, available features, selection, validation and final output. Preview rows live only in the local profile and preview response.

## Synthetic data

The API supports deterministic sklearn-generated samples for all four task types, with configurable seed, size, feature count, noise and missing values. Binary classification also supports minority weights. Generation and project confirmation are explicit actions. Synthetic data is labeled and never substituted automatically.
