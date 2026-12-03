# DSPM model training

The trainer verifies Phase 4 corpus hashes, allowed feature columns, score bounds, annotation origin, and family separation. Default training requires Phase 4 independent human-reviewed partitions. The CLI can also use imported provisional or weak annotations. The opt-in rule-proxy mode derives temporary targets from Phase 4's transparent rule score without changing annotation files. It measures model imitation of that rule.

Random Forest averages many decision trees. XGBoost builds trees in sequence to reduce the errors of earlier trees. Both use the same fitting records and CPU controls. Median imputation is fitted separately within every training fold. Empty columns retain a numeric placeholder with their missing indicator. Two explicit applicability indicators distinguish supervised targets and classification class-balance inputs from tasks where they do not apply. Counts and file sizes optionally use log(1 + value). Tree inputs retain genuine zero values without scaling.

Run `python -m backend.app.dspm.model_cli readiness` to inspect the default readiness state. `train` creates a versioned model, comparison, prediction, training configuration, trace, and feature artifacts under `workspace/dspm`. Active registry state changes only when you explicitly activate a model with reviewed evaluation.
