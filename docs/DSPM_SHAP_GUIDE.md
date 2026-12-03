# TreeSHAP guide

The local tree explainer uses the fitted estimator and its saved preprocessing pipeline. The base prediction plus all TreeSHAP contributions must reconstruct the raw output within absolute tolerance 0.0001 and relative tolerance 0.00001. The displayed score clamps the raw value to 0–100; any difference is a separate clipping adjustment. The report provides beeswarm and waterfall plots from the same measured contributions.

TreeSHAP can explain Random Forest or XGBoost predictions. A faithful explanation of an experimental model explains its rule imitation. It does not show that the recommendation is independently suitable. [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)
