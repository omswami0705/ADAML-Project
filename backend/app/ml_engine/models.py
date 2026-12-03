"""Register CPU estimators, bounded search spaces and deterministic model recommendations."""
from dataclasses import dataclass
from typing import Callable

from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, MiniBatchKMeans
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..schemas.project import ProblemType
from .config import EngineError
from .data import CLASSIFICATION


def xgb_classifier(**params):
    from xgboost import XGBClassifier
    return XGBClassifier(**params)


def xgb_regressor(**params):
    from xgboost import XGBRegressor
    return XGBRegressor(**params)


@dataclass(frozen=True)
class ModelSpec:
    constructor: Callable
    defaults: dict
    search: dict
    scaling: str = "none"
    cost: str = "low"
    sparse: bool = True
    predicts: bool = True
    max_rows: int | None = None

    def create(self, seed, cluster_count, params):
        defaults = dict(self.defaults)
        if "random_state" in defaults:
            defaults["random_state"] = seed
        if "n_clusters" in defaults:
            defaults["n_clusters"] = cluster_count
        return self.constructor(**(defaults | params))


DEPTH = {"max_depth": [3, 6, 10]}
TREES = DEPTH | {"n_estimators": [30, 60, 100]}
NEIGHBORS = {"n_neighbors": [1, 3, 5]}
PENALTY = {"C": [0.1, 1.0, 10.0]}
ALPHA = {"alpha": [0.01, 0.1, 1.0, 10.0]}
CLUSTERS = {"n_clusters": [2, 3, 4, 5, 6]}
SEED = {"random_state": 42}
FOREST = SEED | {"n_jobs": 1, "n_estimators": 60, "max_depth": 10}
BOOST = SEED | {"n_estimators": 60, "max_depth": 3}
XGB = BOOST | {"n_jobs": 1, "tree_method": "hist", "device": "cpu"}

CLASSIFIERS = {
    "logistic_regression": ModelSpec(LogisticRegression, {"max_iter": 1000}, PENALTY, "standard"),
    "decision_tree_classifier": ModelSpec(DecisionTreeClassifier, SEED, DEPTH),
    "random_forest_classifier": ModelSpec(RandomForestClassifier, FOREST, TREES, cost="medium"),
    "knn_classifier": ModelSpec(KNeighborsClassifier, {"n_neighbors": 3, "n_jobs": 1}, NEIGHBORS, "standard", "medium"),
    "svc": ModelSpec(SVC, SEED | {"probability": True, "cache_size": 128}, PENALTY, "standard", "high", max_rows=5000),
    "gaussian_nb": ModelSpec(GaussianNB, {}, {"var_smoothing": [1e-9, 1e-7, 1e-5]}, sparse=False),
    "gradient_boosting_classifier": ModelSpec(GradientBoostingClassifier, BOOST, TREES, cost="high", max_rows=20000),
    "xgboost_classifier": ModelSpec(xgb_classifier, XGB, TREES, cost="medium"),
}
REGRESSORS = {
    "linear_regression": ModelSpec(LinearRegression, {"n_jobs": 1}, {}),
    "ridge": ModelSpec(Ridge, {}, ALPHA, "standard"),
    "lasso": ModelSpec(Lasso, {"max_iter": 3000}, ALPHA, "standard"),
    "decision_tree_regressor": ModelSpec(DecisionTreeRegressor, SEED, DEPTH),
    "random_forest_regressor": ModelSpec(RandomForestRegressor, FOREST, TREES, cost="medium"),
    "knn_regressor": ModelSpec(KNeighborsRegressor, {"n_neighbors": 3, "n_jobs": 1}, NEIGHBORS, "standard", "medium"),
    "svr": ModelSpec(SVR, {"cache_size": 128}, PENALTY, "standard", "high", max_rows=5000),
    "gradient_boosting_regressor": ModelSpec(GradientBoostingRegressor, BOOST, TREES, cost="high", max_rows=20000),
    "xgboost_regressor": ModelSpec(xgb_regressor, XGB, TREES, cost="medium"),
}
CLUSTERERS = {
    "kmeans": ModelSpec(KMeans, SEED | {"n_clusters": 3, "n_init": 10}, CLUSTERS, "standard", "medium"),
    "minibatch_kmeans": ModelSpec(MiniBatchKMeans, SEED | {"n_clusters": 3, "n_init": 3}, CLUSTERS, "standard"),
    "dbscan": ModelSpec(DBSCAN, {"n_jobs": 1, "eps": 0.5, "min_samples": 5}, {"eps": [0.25, 0.5, 0.75, 1.0], "min_samples": [3, 5, 8]}, "standard", "high", predicts=False, max_rows=5000),
    "agglomerative": ModelSpec(AgglomerativeClustering, {"n_clusters": 3}, CLUSTERS | {"linkage": ["ward", "complete", "average"]}, "standard", "high", sparse=False, predicts=False, max_rows=5000),
}


def registry(task):
    if task in CLASSIFICATION:
        return CLASSIFIERS
    return REGRESSORS if task == ProblemType.REGRESSION else CLUSTERERS


def recommend(task, frame, request, resources, imbalance=False):
    specs = registry(task)
    numeric = frame.select_dtypes(include="number").shape[1]
    rows, columns = frame.shape
    missing = bool(frame.isna().any().any())
    prefer_light = resources["available_ram_bytes"] < 2 * 1024**3 or rows > 15000 or columns > 70
    if task in CLASSIFICATION:
        defaults = ["logistic_regression", "decision_tree_classifier", "random_forest_classifier"]
    elif task == ProblemType.REGRESSION:
        defaults = ["ridge", "decision_tree_regressor", "random_forest_regressor"]
    else:
        defaults = ["minibatch_kmeans", "kmeans"] if rows > 5000 else ["kmeans", "minibatch_kmeans", "agglomerative"]
    if prefer_light:
        defaults = [name for name in defaults if specs[name].cost != "high"][:2]
    if request.models and len(set(request.models)) != len(request.models):
        raise EngineError("Model preferences must be unique.")
    if len(request.models) > request.limits.max_models:
        raise EngineError("Requested models exceed max_models.")
    if set(request.parameters).difference(request.models or defaults[:request.limits.max_models]):
        raise EngineError("Parameter overrides require a selected model.")
    recommendations = []
    for name in (request.models or defaults)[:request.limits.max_models]:
        spec = specs.get(name)
        if spec is None or (spec.max_rows and rows > spec.max_rows):
            raise EngineError(f"Model is unsupported for this task or dataset size: {name}")
        overrides = request.parameters.get(name, {})
        for key, value in overrides.items():
            if key not in spec.search or value not in spec.search[key] or isinstance(value, bool):
                raise EngineError(f"Unsupported parameter or value for {name}: {key}")
        reason = "Requested explicitly" if request.models else "Bounded CPU candidate for this task and dataset size"
        reason += f"; {numeric}/{columns} numeric features"
        if missing:
            reason += "; pipeline imputes missing features"
        balancing = {}
        if imbalance:
            reason += "; use macro F1 for imbalanced classes"
            if name in {"logistic_regression", "decision_tree_classifier", "random_forest_classifier", "svc"}:
                balancing["class_weight"] = "balanced"
        recommendations.append({
            "name": name, "reason": reason, "estimated_cost": spec.cost,
            "scaling": spec.scaling, "sparse_compatible": spec.sparse,
            "supports_prediction": spec.predicts, "max_rows": spec.max_rows,
            "primary_metric": "macro_f1" if task in CLASSIFICATION else ("rmse" if task == ProblemType.REGRESSION else "silhouette"),
            "parameters": spec.defaults | balancing | ({"random_state": request.limits.seed} if "random_state" in spec.defaults else {}) | ({"n_clusters": request.cluster_count} if "n_clusters" in spec.defaults else {}) | overrides,
        })
    return recommendations
