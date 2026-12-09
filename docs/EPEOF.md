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

Supervised folds measure the most-frequent class or mean regression baseline. The policy uses macro F1 or RMSE. Clustering uses silhouette for comparison and reports an in-sample evaluation. Fold-score spread is a stability proxy for supervised candidates. Clustering has no measured stability component in this implementation.

Suitability weights are 40% performance, 20% fold stability, 15% resources, 15% successful execution and 10% interpretability. Macro F1 uses its natural scale. RMSE uses baseline divided by baseline plus RMSE. Silhouette maps from -1 to 1 onto 0 to 1. Stability uses inverse relative fold standard deviation. Resource score uses elapsed wall time as a fraction of the configured timeout, so close ranks can vary with runtime conditions. Interpretability uses a documented heuristic. Applicable weights are renormalized when evidence is missing. These weights are an engineering policy.

The trainer rejects overlapping supervised partitions and checks for target inclusion. Candidate pipelines must produce finite transformed values and valid dimensions. After serialization, the trainer reloads its own model and compares predictions on a development sample. The final test partition stays outside candidate selection and corrections. Reports include the dataset SHA-256, partition hashes, evaluation and score contributions.

## Verification scope

The existing ML tests exercise binary classification, multiclass classification, regression and clustering on real data. The assessment regression test injects nonfinite transforms and checks normalized scoring with a missing component. Developer Console shows candidate results in Training and evaluation. Exports include assessment reports when reports are enabled.

The current policy does not parse natural-language performance thresholds, measure clustering resampling stability, route corrections between agents, or produce the full fault-injection and experimental comparison requested in the brief. Data leakage checks cover recorded structure and exact row fingerprints. Semantic leakage remains a manual review task. Saved historical runs may predate these reports. Independent DSPM labeling remains separate.
