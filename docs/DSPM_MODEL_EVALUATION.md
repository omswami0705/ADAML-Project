# Model evaluation

MAE averages error sizes in suitability points. MSE averages squared errors. RMSE takes the square root of MSE to return to suitability points. R² compares squared errors with a constant mean predictor; it can be negative. Pearson measures linear association. Spearman measures ordering agreement. Undefined results remain null.

The training fold outcomes guide tuning. The validation partition supplies a common comparison set for mean, median, the rule baseline, Random Forest, and XGBoost. The trainer selects from the two tree models. It freezes the winner before opening test metrics. If Phase 4 provides a verified dataset-disjoint subset, it is evaluated separately.

Rule-proxy experiment metrics measure agreement with the rule that created the target. The baseline reproduces its own score by construction. Those results cannot establish recommendation quality, independent validation, or production readiness.
