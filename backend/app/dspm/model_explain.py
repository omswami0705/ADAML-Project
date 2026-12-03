"""Explain fitted tree pipelines with real TreeSHAP, additivity checks and held-out importance."""
from time import monotonic

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from ..dataset_engine.discovery import FEATURES
from .features import schema, validate_vector
from .model_data import TARGET

ABS_TOL = 1e-4
REL_TOL = 1e-5


def frame_for(values, problem_type=None):
    normalized = {key: values.get(key) for key in FEATURES}
    if set(values) != set(FEATURES):
        raise ValueError("Provide exactly the approved DSPM raw features.")
    validate_vector(normalized)
    return pd.DataFrame([{**normalized, "problem_type": problem_type or ""}])


def shap_values(pipeline, frame):
    prepare, model = pipeline["prepare"], pipeline["model"]
    transformed = prepare.transform(frame)
    names = prepare.get_feature_names_out().tolist()
    with threadpool_limits(limits=2):
        explanation = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(transformed, check_additivity=False)
        raw = pipeline.predict(frame)
    values = np.asarray(explanation.values, dtype=float)
    base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    if base.size == 1:
        base = np.repeat(base, len(frame))
    if values.shape != transformed.shape or not np.allclose(base + values.sum(axis=1), raw, atol=ABS_TOL, rtol=REL_TOL):
        raise ValueError("TreeSHAP did not reconstruct the raw prediction within tolerance.")
    return names, transformed, values, base, raw


def global_importance(pipeline, validation, seed):
    sample = validation.sample(n=min(100, len(validation)), random_state=seed)
    names, inputs, contributions, base, raw = shap_values(pipeline, sample)
    with threadpool_limits(limits=2):
        permutation = permutation_importance(pipeline["model"], inputs, sample[TARGET],
                                            scoring="neg_mean_absolute_error", n_repeats=4, random_state=seed, n_jobs=1)
    definitions = {item["name"]: item["formula"] for item in schema()["columns"]}
    model = pipeline["model"]
    importance = {}
    for method, values in (
        ("random_forest_impurity" if hasattr(model, "estimators_") else "xgboost_gain", model.feature_importances_),
        ("validation_permutation_mae", permutation.importances_mean),
        ("mean_absolute_shap", np.abs(contributions).mean(axis=0)),
    ):
        results = sorted(zip(names, values), key=lambda item: -float(item[1]))
        importance[method] = [{"feature": name, "importance": float(value), "rank": index + 1,
                               "description": definitions.get(origin(name), "Missingness or task applicability flag.")}
                              for index, (name, value) in enumerate(results)]
    return importance, {"rows": len(sample), "names": names, "inputs": inputs.tolist(), "contributions": contributions.tolist(),
                        "max_additivity_error": float(np.max(np.abs(base + contributions.sum(axis=1) - raw)))}


def origin(name):
    if name in FEATURES:
        return name
    return name.removeprefix("missing_").removeprefix("not_applicable_")


def explain(pipeline, record, values, dataset_id, problem_type=None):
    tick = monotonic()
    frame = frame_for(values, problem_type)
    names, inputs, contributions, base, raw = shap_values(pipeline, frame)
    raw_score = float(raw[0])
    displayed = float(np.clip(raw_score, 0, 100))
    factors = [{"feature": name, "original_feature": origin(name), "transformed_value": float(inputs[0, i]),
                "contribution": float(contributions[0, i])} for i, name in enumerate(names)]
    combined = {name: sum(item["contribution"] for item in factors if item["original_feature"] == name) for name in FEATURES}
    return {"dataset_id": dataset_id, "raw_prediction": raw_score, "displayed_suitability_score": displayed,
            "clipping_adjustment": displayed - raw_score, "model_name": record["algorithm"], "model_version": record["model_id"],
            "feature_schema_version": record["feature_schema_version"], "readiness": record["readiness"],
            "prediction_duration_seconds": monotonic() - tick, "explanation_available": True,
            "explanation_method": "TreeSHAP tree_path_dependent", "base_prediction": float(base[0]),
            "input_features": values, "feature_contributions": factors, "aggregated_contributions": combined,
            "positive_factors": sorted((name for name in combined if combined[name] > 0), key=combined.get, reverse=True),
            "negative_factors": sorted((name for name in combined if combined[name] < 0), key=combined.get),
            "additivity_error": abs(float(base[0] + contributions[0].sum() - raw_score)),
            "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL},
            "missing_information": [name for name, value in values.items() if value is None]}


def compare(left, right):
    if left["model_version"] != right["model_version"]:
        raise ValueError("Comparisons require the same fitted model version.")
    return {"left": left["dataset_id"], "right": right["dataset_id"],
            "raw_score_difference": left["raw_prediction"] - right["raw_prediction"],
            "displayed_score_difference": left["displayed_suitability_score"] - right["displayed_suitability_score"],
            "base_difference": left["base_prediction"] - right["base_prediction"],
            "clipping_difference": left["clipping_adjustment"] - right["clipping_adjustment"],
            "features": [{"feature": name, "left_value": left["input_features"][name], "right_value": right["input_features"][name],
                          "left_contribution": left["aggregated_contributions"][name], "right_contribution": right["aggregated_contributions"][name],
                          "contribution_difference": left["aggregated_contributions"][name] - right["aggregated_contributions"][name]}
                         for name in FEATURES]}


def sensitivity(pipeline, values, feature, alternatives, problem_type=None):
    if feature not in FEATURES:
        raise ValueError("Select an approved raw DSPM input.")
    frame = pd.concat([frame_for({**values, feature: value}, problem_type) for value in alternatives], ignore_index=True)
    raw = pipeline.predict(frame)
    return {"method": "hypothetical one-feature perturbation; noncausal", "feature": feature, "original": values[feature],
            "points": [{"value": value, "raw": float(score), "displayed": float(np.clip(score, 0, 100))}
                       for value, score in zip(alternatives, raw, strict=True)]}
