# Hyperparameter optimization

Fast mode fits default models and records grouped cross-validation. Add `--optimize` to run two independent seeded Optuna searches. The default limit is 15 trials per model and three folds. Trials run sequentially and use up to two CPU threads per estimator. The API accepts a bounded optimization timeout per study. It is checked between trials.

Each trial fits a new preprocessing pipeline on the training-side problem families. The optimization objective is one minus NDCG@5 when at least three usable problem groups support it; MAE is used otherwise. The final held-out validation set has its own predeclared selection criterion. Tuning retains defaults if the search fails to improve the training-fold objective. Test data is excluded from both decisions.

Trial results, chosen hyperparameters, learning curves and available hyperparameter importances are saved as versioned artifacts.
