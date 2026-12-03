# Local ML engine

ADAML Phase 2 trains binary and multiclass classifiers, regressors, and clustering models on local CSV data. It uses pandas, NumPy, SciPy, sklearn, XGBoost, Optuna, and Joblib. The engine uses CPU execution and has no dependency on an inference server.

## Run independently

Run the Windows setup script first. Create a UTF-8 JSON request file, for example `workspace/datasets/request.json`. For the CLI, the CSV path is relative to the current directory or absolute. The HTTP API uses paths relative to the configured workspace.

```json
{
  "dataset": "workspace/datasets/flowers.csv",
  "target": "species",
  "problem_type": "multiclass_classification",
  "models": ["logistic_regression", "random_forest_classifier"],
  "optimize": false,
  "limits": {"max_models": 3, "folds": 3, "timeout_seconds": 300}
}
```

```powershell
.\.venv\Scripts\python.exe -m backend.app.ml_engine validate workspace/datasets/request.json
.\.venv\Scripts\python.exe -m backend.app.ml_engine profile workspace/datasets/request.json
.\.venv\Scripts\python.exe -m backend.app.ml_engine recommend workspace/datasets/request.json
.\.venv\Scripts\python.exe -m backend.app.ml_engine train workspace/datasets/request.json
.\.venv\Scripts\python.exe -m pytest -q -s
```

Use `--workspace` to choose a different output location. The reusable in-process entry points are `engine.inspect` and `engine.run`. Use `RunManager` for enforced timeouts and process isolation. Callers that start workers from their own scripts must guard their entry point with `if __name__ == "__main__"` on Windows.

## Workflow

1. Validate file size, encoding, delimiter, headers, row shape, target and dataset suitability. An explicit problem type takes precedence. Ambiguous targets require explicit clarification.
2. Profile the source. Optionally remove exact duplicates from a copy. Identical supervised inputs share a partition, including in cross-validation. Fit transformations within the estimator pipeline on each training fold.
3. Rank models by macro F1, lowest RMSE or highest silhouette. Optional seeded Optuna searches retain the baseline and track completed and failed trials. Clustering scores use the fitted dataset and exclude DBSCAN noise from distance metrics.
4. Refit the selected supervised pipeline on the training split and evaluate once on the holdout. Export predictions or cluster assignments, visualization data, reports and supported serialized pipelines.

## Outputs

Runs live in `workspace/runs/<uuid>/`. The profile, preprocessing and feature reports describe data and transformations. The recommendations, training and comparison reports identify candidate parameters, scores, failures, ranking, and selection rationale. The evaluation report identifies its split. The visualization report includes Plotly-ready data and the model metadata records the input schema, prediction support, seed and library versions. The artifacts folder contains `predictions.csv` for supervised runs, `cluster_assignments.csv` for clustering, and `best_model.joblib` for winners with native prediction. Load only trusted local Joblib artifacts. For example, pass a compatible pandas DataFrame directly to the loaded pipeline's `predict` method. Classification outputs use original label values.

Phase 1's `events.jsonl` and per-agent input/output snapshots record engineering, selection, training and evaluation. Raw rows are excluded from trace events. The profile contains a bounded preview and prediction reports contain original targets. These are local workspace files.

## Resource envelope

Defaults are one active worker per backend process, sequential candidate and trial execution, up to two native threads, three candidates, three folds, ten trials per candidate when enabled, 64 MiB input files, 50,000 rows, 150 columns, an estimated 256 MiB dataset/preprocessing budget, and a 300-second deadline. RAM and storage are checked with psutil. Native pools are limited with threadpoolctl and estimators with internal jobs use one. Preprocessing memory is an estimate. It is not an OS process RSS limit. Standalone API inspection runs in FastAPI's thread pool. The process deadline applies to training and includes startup. Cancellation checks between stages and folds, with forced worker termination if needed. A cancelled or failed run may leave diagnostic reports or partial output files. Consumers should use model artifacts only after status is complete.
