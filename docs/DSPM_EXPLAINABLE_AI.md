# DSPM explainable AI

The model uses the versioned numerical feature whitelist. Transformation evidence lists original values, imputed and transformed values, and missingness or applicability flags. Tree importance describes overall model behavior. Permutation importance measures how validation error changes when a feature is shuffled. Mean absolute TreeSHAP shows the average magnitude of contributions on a bounded validation sample.

Individual explanations include the model base value and every transformed input's contribution. Related flags are summed into an original-feature contribution for easier inspection. Candidate comparisons present score differences and side-by-side feature evidence. Sensitivity probes change one hypothetical input while preserving the dataset and original evidence. These measurements describe model behavior and do not establish causality.
