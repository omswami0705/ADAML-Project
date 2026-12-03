# Supported algorithms

The registry records the problem family, estimator, fixed defaults, Optuna search values, scaling, sparse compatibility, cost and row caps where applicable. The current pipeline bounds dense one-hot expansion to accommodate dense-only estimators and consistent clustering metrics.

| Task | Registry keys |
| --- | --- |
| Binary and multiclass classification | logistic_regression, decision_tree_classifier, random_forest_classifier, knn_classifier, svc, gaussian_nb, gradient_boosting_classifier, xgboost_classifier |
| Regression | linear_regression, ridge, lasso, decision_tree_regressor, random_forest_regressor, knn_regressor, svr, gradient_boosting_regressor, xgboost_regressor |
| Clustering | kmeans, minibatch_kmeans, dbscan, agglomerative |

Recommendations favor CPU-friendly candidates and consider row and feature counts, categorical features, missing values, detected imbalance and available RAM. Users can list model keys and pass supported per-model parameter overrides from the registry's bounded search space. For k-means, minibatch and agglomerative, use `cluster_count` to configure the starting cluster count. DBSCAN uses `eps` and `min_samples` from its allowed settings. SVM, DBSCAN and agglomerative runs are capped at 5,000 candidate rows and sklearn gradient boosting at 20,000.

Classification reports accuracy, balanced accuracy, macro precision and recall, macro and weighted F1, per-class results, confusion matrix and ROC-AUC when available. Regression reports MAE, MSE, RMSE, R² and MAPE as a fraction when all actual targets are nonzero. Clustering reports silhouette, Davies–Bouldin, Calinski–Harabasz, cluster counts and sizes, and noise percentage. Undefined metrics are JSON null. A configuration with undefined silhouette is ineligible for selection. DBSCAN and agglomerative results include fitted assignments and metadata only. K-means and minibatch K-means support prediction for new compatible inputs.
