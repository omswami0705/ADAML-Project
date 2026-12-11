"""Score and validate complete ADAML pipelines using development evidence only."""
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse

WEIGHTS = {"performance": .40, "generalization": .20, "resources": .15,
           "execution": .15, "interpretability": .10}


def criteria(task, request, metric):
    return {"version": 1, "task": task, "target": request.target, "primary_metric": metric,
            "direction": "minimize" if metric == "rmse" else "maximize",
            "constraints": [constraint.model_dump() for constraint in request.acceptance], "comparison": "development folds; final holdout excluded",
            "seed": request.limits.seed, "selection_policy": request.evaluation_policy, "budget": request.limits.model_dump(), "weights": WEIGHTS}


def fingerprints(frame, dropped):
    return pd.util.hash_pandas_object(frame.drop(columns=dropped), index=False).to_numpy()


def split_evidence(train, test, request):
    left = fingerprints(train, request.preprocessing.drop_columns)
    right = fingerprints(test, request.preprocessing.drop_columns) if test is not None else np.array([], dtype=np.uint64)
    return {"development_rows": len(left), "test_rows": len(right),
            "development_sha256": hashlib.sha256(left.tobytes()).hexdigest(),
            "test_sha256": hashlib.sha256(right.tobytes()).hexdigest() if test is not None else None,
            "overlap": int(np.intersect1d(left, right).size)}


def transformed(pipeline, frame):
    values = pipeline[:-1].transform(frame)
    dense_values = values.data if sparse.issparse(values) else np.asarray(values)
    if len(values.shape) != 2 or values.shape[0] != len(frame) or not values.shape[1]:
        raise ValueError("Invalid transformed feature dimensions.")
    if not np.isfinite(dense_values).all():
        raise ValueError("Nonfinite transformed features.")


def score(report, metric, baseline, budget):
    value = report["score"]
    folds = report["validation"].get("fold_scores")
    deviation = float(np.std(folds)) if folds else None
    performance = (baseline / (baseline + value) if baseline + value else .5) if metric == "rmse" else (
        (value + 1) / 2 if metric == "silhouette" else value)
    resampling = report["validation"].get("resampling_adjusted_rand")
    stability = max(0, float(np.mean(resampling))) if resampling else None
    parts = {"performance": performance,
             "generalization": 1 / (1 + deviation / (abs(value) or 1)) if deviation is not None else stability,
             "resources": max(0, 1 - report["duration_seconds"] / budget),
             "execution": 1,
             "interpretability": 1 if report["model"].startswith(("linear_", "logistic_", "decision_tree")) else .5}
    applicable = sum(WEIGHTS[name] for name, number in parts.items() if number is not None)
    contributions = {name: 100 * number * WEIGHTS[name] / applicable
                     for name, number in parts.items() if number is not None}
    return {"policy_version": 1, "components": parts, "weights": WEIGHTS,
            "contributions": contributions, "score": sum(contributions.values()),
            "baseline": baseline, "fold_std": deviation,
            "resource_measurement": "candidate wall time divided by configured timeout",
            "interpretability_policy": "linear models and individual trees receive full credit"}
