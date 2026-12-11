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

Supervised folds measure the most-frequent class or mean regression baseline. The policy uses macro F1 or RMSE. Clustering compares candidates with development silhouette. Final evaluation uses a disjoint holdout. Predictive clusterers use their frozen fitted pipeline. Transductive algorithms replicate the frozen estimator configuration on holdout rows transformed by the development preprocessor. Fold-score spread is a stability proxy for supervised candidates. Clustering stability uses adjusted Rand agreement with two seeded fits on 80% subsamples.

Suitability weights are 40% performance, 20% fold stability, 15% resources, 15% successful execution and 10% interpretability. Macro F1 uses its natural scale. RMSE uses baseline divided by baseline plus RMSE. Silhouette maps from -1 to 1 onto 0 to 1. Stability uses inverse relative fold standard deviation. Resource score uses elapsed wall time as a fraction of the configured timeout, so close ranks can vary with runtime conditions. Interpretability uses a documented heuristic. Applicable weights are renormalized when evidence is missing. These weights are an engineering policy.

The trainer rejects overlapping partitions and checks for target inclusion. Candidate pipelines must produce finite transformed values and valid dimensions. After serialization, the trainer reloads its own model and compares predictions on a development sample. The final test partition stays outside candidate selection and corrections. Reports include the dataset SHA-256, partition hashes, evaluation and score contributions.

## Verification scope

The existing ML tests exercise binary classification, multiclass classification, regression and clustering on real data. The assessment regression test injects nonfinite transforms and checks normalized scoring with a missing component. Developer Console shows candidate results in Training and evaluation. Exports include assessment reports when reports are enabled.

Explicit metric-first thresholds such as “accuracy at least 95%” are captured from the prompt and frozen before training. The final evaluation reports each threshold with its measured value and blocks publication if a mandatory check fails. The standalone exporter verifies the dataset checksum, extracts its ZIP, and executes the exported evaluation and prediction commands before publishing it.

## Cross-agent correction

Evaluation reads the worker failure and candidate checks. A supported diagnosis routes back through LangGraph to the responsible agent. The graph invalidates active outputs and preserves the previous evidence. Replacement executions and outputs appear in the correction history. Resource correction keeps the selected CSV and preprocessing plan. Development correction keeps the fitted model and its recorded evaluation. Repeating the same failure or reaching two corrections stops automatic reprocessing.

The worker checks serialization on development examples before opening the holdout. When final testing has started, a failure cannot reuse that holdout for corrective training. For predictive models, standalone export verification recomputes metrics with the frozen model and compares them with the recorded evaluation.

## Comparative study

Run the study in a short Windows workspace path so nested evidence and export files stay within path limits.

```powershell
python -m backend.tests.epeof_experiment --workspace "$env:TEMP/eps-study" --report workspace/reports/epeof/verified
python -m backend.tests.epeof_report workspace/reports/epeof/verified <original-brief-path>
```

The study independently executes the graph for performance-only ranking, suitability ranking without correction, and suitability ranking with correction. Each arm starts with the same dataset, task, initial candidate policy, seed and compute budget. Ordinary cases cover binary classification, imbalanced binary classification, multiclass classification, regression, and clustering. The separately labelled controlled case gives a numeric Iris feature an ordinal string mapping.

Reported peak memory is the Windows worker peak working set. Prediction timing measures an eight-row development probe. Workflow time includes graph execution and excludes standalone export verification. The traceability report records open fault, recovery, validation and visualization requirements. Structural and exact-row checks do not detect semantic leakage. Independent DSPM annotation remains separate.
