# Explainable pipeline evaluation and optimization

The existing CPU trainer already used fold-local preprocessing and an untouched supervised holdout. The new assessment runs inside that trainer. The eight-agent graph delegates fitting to the same worker. Its inspection snapshot and optional export reports now include the pipeline assessment.

```mermaid
flowchart LR
    A[Task and resource policy] --> B[Development and final split]
    B --> C[Candidate preprocessing and estimator]
    C --> D[Fit and validate inside development folds]
    D -->|Failed automatic scaling variant| E[Restore original scaling and repeat]
    E --> D
    D --> F[Score eligible candidates]
    F --> G[Refit highest eligible candidate]
    G --> H[Evaluate once on final holdout]
    H --> I[Verify saved model predictions]
    I --> J[Inspection and export]
```

Candidates record the estimator, parameters, preprocessing, validation result, stage duration, trial history and any correction. Automatic scaling variants use robust scaling for estimators that request standard scaling. A failed variant gets one attempt with the original scaling policy. Each attempt uses fresh fits. Completed correction details are saved with the candidate and emitted to the training trace.

Supervised folds measure the most-frequent class or mean regression baseline. The policy uses macro F1 or RMSE. Clustering uses silhouette for comparison and reports an in-sample evaluation. Fold-score spread is a stability proxy for supervised candidates. Clustering stability uses adjusted Rand agreement with two seeded fits on 80% subsamples.

Suitability weights are 40% performance, 20% fold stability, 15% resources, 15% successful execution and 10% interpretability. Macro F1 uses its natural scale. RMSE uses baseline divided by baseline plus RMSE. Silhouette maps from -1 to 1 onto 0 to 1. Stability uses inverse relative fold standard deviation. Resource score uses elapsed wall time as a fraction of the configured timeout, so close ranks can vary with runtime conditions. Interpretability uses a documented heuristic. Applicable weights are renormalized when evidence is missing. These weights are an engineering policy.

The trainer rejects overlapping supervised partitions and checks for target inclusion. Candidate pipelines must produce finite transformed values and valid dimensions. After serialization, the trainer reloads its own model and compares predictions on a development sample. The final test partition stays outside candidate selection and corrections. Reports include the dataset SHA-256, partition hashes, evaluation and score contributions.

## Verification scope

The existing ML tests exercise binary classification, multiclass classification, regression and clustering on real data. The assessment regression test injects nonfinite transforms and checks normalized scoring with a missing component. Developer Console shows candidate results in Training and evaluation. Exports include assessment reports when reports are enabled.

Explicit metric-first thresholds such as “accuracy at least 95%” are captured from the prompt and frozen before training. The final evaluation reports each threshold with its measured value and blocks publication if a mandatory check fails. The standalone exporter verifies the dataset checksum, extracts its ZIP, and executes the exported evaluation and prediction commands before publishing it.

Run the four-task comparison from the repository root with `python -m backend.tests.epeof_comparison`. It writes measured results and artifact paths to `workspace/reports/epeof/comparison.json`. The comparison ranks the same eligible development candidates by raw predictive score and by suitability. On the verification run, both rules chose logistic regression for binary classification and a decision tree for multiclass classification. Suitability selected a tree over ridge for regression and MiniBatch K-Means over K-Means for clustering. Close scores can vary with elapsed time.

Correction currently runs within the training worker. The controlled scaling test demonstrates one real retry with fresh fits. Inter-agent correction routing, the broader fault-injection scenarios, and the matched three-system research experiment remain open. Data leakage checks cover recorded structure and exact row fingerprints. Semantic leakage remains a manual review task. Saved historical runs may predate these reports. Independent DSPM labeling remains separate.
