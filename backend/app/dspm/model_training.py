"""Fit and compare CPU tree pipelines, tune within training families and evaluate the frozen winner."""
import json
from importlib.metadata import version
from time import monotonic
from typing import Literal
from uuid import uuid4

import joblib
import numpy as np
import optuna
import psutil
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from ..agents.base import AgentName
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..tracing.writer import TraceEvent, TraceWriter
from .annotations import write_csv
from .model_data import COLUMNS, TARGET, DataError, ModelInputs, load
from .model_metrics import evaluate
from .model_registry import directory
from .preparation import digest
from .schemas import VERSION, utc


class TrainingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["reviewed", "imported-proxy", "rule-proxy"] = "reviewed"
    optimize: bool = False
    trials: int = Field(15, ge=1, le=30)
    folds: int = Field(3, ge=2, le=5)
    seed: int = Field(42, ge=0, le=2**32-1)
    optimization_timeout: float = Field(120, gt=0, le=1200)
    log_sizes: bool = True


ALGORITHMS = ("random_forest", "xgboost")


def make_pipeline(name, options, parameters=None):
    if name == "random_forest":
        config = {"n_estimators": 150, "max_depth": 10, "min_samples_split": 4, "min_samples_leaf": 2,
                  "max_features": 1.0, "bootstrap": True, "n_jobs": 2, "random_state": options.seed}
        constructor = RandomForestRegressor
    else:
        config = {"objective": "reg:squarederror", "n_estimators": 150, "max_depth": 4, "learning_rate": 0.05,
                  "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "device": "cpu",
                  "n_jobs": 2, "random_state": options.seed}
        constructor = XGBRegressor
    return Pipeline([("prepare", ModelInputs(options.log_sizes)), ("model", constructor(**(config | (parameters or {}))))])


def search_space(name, trial):
    config = {"n_estimators": trial.suggest_int("n_estimators", 60, 180, step=30),
              "max_depth": trial.suggest_int("max_depth", 3, 12)}
    if name == "random_forest":
        return config | {"min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                         "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                         "max_features": trial.suggest_float("max_features", 0.45, 1), "bootstrap": trial.suggest_categorical("bootstrap", [True, False])}
    return config | {"learning_rate": trial.suggest_float("learning_rate", 0.025, 0.2, log=True),
                     "subsample": trial.suggest_float("subsample", 0.65, 1), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1),
                     "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
                     "reg_alpha": trial.suggest_float("reg_alpha", 0, 1), "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 3)}


def run(root, options, run_id=None, checkpoint=lambda: None):
    run_id = run_id or uuid4()
    run_directory(root.parent, run_id)
    logs = directory(directory(root, "training_runs", True), str(run_id), True)
    trace = TraceWriter(root.parent, run_id)
    history = []
    started = monotonic()
    process = psutil.Process()

    def event(name, **details):
        payload = {"message": name.replace(".", " ").replace("_", " ").capitalize(), **details}
        event = TraceEvent(agent=AgentName.TRAINING, operation=f"dspm.{name}", tool="dspm.model_training",
            input_source="phase4_workspace", output_destination=f"dspm/training_runs/{run_id}",
            duration_ms=(monotonic() - started) * 1000, tool_result=payload)
        trace.record(event)
        history.append(event.model_dump(mode="json"))
        write_json(logs / "tool_calls.json", history)
        with (logs / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(event.model_dump_json() + "\n")

    write_json(logs / "input.json", options.model_dump())
    event("training.started", mode=options.mode)
    checkpoint()
    parts, readiness = load(root, options.mode)
    write_json(logs / "dataset_validation.json", readiness)
    event("data.validation.completed", status=readiness["status"])
    if not parts:
        event("training.blocked", reason=readiness["reason"])
        raise DataError(readiness["reason"])
    train, validation, test = (parts[key] for key in ("train", "validation", "test"))
    groups = train.problem_family_id
    folds = list(GroupKFold(n_splits=min(options.folds, groups.nunique())).split(train, groups=groups))
    ranking_possible = sum(group[TARGET].nunique() > 1 and len(group) >= 5 for _, group in train.groupby("problem_id")) >= 3
    holdout_ranking = sum(group[TARGET].nunique() > 1 and len(group) >= 5 for _, group in validation.groupby("problem_id")) >= 3
    cv_policy = "ndcg_at_5" if ranking_possible else "mae"
    policy = "ndcg_at_5" if holdout_ranking else "mae"
    candidates, cv_results, trials, hyperparameters, fitted, predictions = {}, {}, [], {}, {}, {}
    trial_importance = {}
    event("training.policy", validation_policy=policy, optimization_policy=cv_policy, folds=len(folds))

    def cross_validate(name, parameters):
        out_of_fold = np.empty(len(train))
        reports = []
        for train_ids, val_ids in folds:
            checkpoint()
            left, right = train.iloc[train_ids], train.iloc[val_ids]
            if set(left.problem_family_id) & set(right.problem_family_id):
                raise DataError("Cross-validation family overlap.")
            pipeline = make_pipeline(name, options, parameters).fit(left, left[TARGET])
            predicted = np.clip(pipeline.predict(right), 0, 100)
            out_of_fold[val_ids] = predicted
            reports.append({"training_rows": len(left), "validation_rows": len(right),
                            "validation_families": sorted(set(right.problem_family_id)),
                            "mae": evaluate(right, predicted)["mae"]})
        return evaluate(train, out_of_fold), reports

    def score(metrics):
        if cv_policy == "ndcg_at_5" and metrics["ranking"]["ndcg_at_5"] is not None:
            return 1 - metrics["ranking"]["ndcg_at_5"]
        return metrics["mae"]

    with threadpool_limits(limits=2):
        for name in ALGORITHMS:
            checkpoint()
            tick = monotonic()
            event("model.training.started", model=name)
            cv, fold_reports = cross_validate(name, {})
            best, parameters = score(cv), {}
            if options.optimize:
                study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=options.seed))
                def objective(trial):
                    selected = search_space(name, trial)
                    result, _ = cross_validate(name, selected)
                    return score(result)
                def progress(_study, trial):
                    event("optimization.trial.completed", model=name, trial=trial.number, value=trial.value, state=trial.state.name)
                study.optimize(objective, n_trials=options.trials, timeout=options.optimization_timeout,
                               callbacks=[progress], n_jobs=1)
                trials.extend({"model": name, "trial": item.number, "value": item.value,
                               "state": item.state.name, "parameters": item.params} for item in study.trials)
                if len(study.trials) >= 5:
                    try:
                        trial_importance[name] = optuna.importance.get_param_importances(
                            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=options.seed)
                        )
                    except (RuntimeError, ValueError):
                        pass
                if study.best_value < best:
                    parameters = study.best_params
                    cv, fold_reports = cross_validate(name, parameters)
            fitted[name] = make_pipeline(name, options, parameters).fit(train, train[TARGET])
            estimator = fitted[name]["model"]
            hyperparameters[name] = estimator.get_params()
            cv_results[name] = {"aggregate": cv, "folds": fold_reports}
            predict_started = monotonic()
            predictions[name] = np.clip(fitted[name].predict(validation), 0, 100)
            inference_seconds = monotonic() - predict_started
            tree_info = ({"trees": len(estimator.estimators_), "mean_depth": float(np.mean([tree.get_depth() for tree in estimator.estimators_]))}
                         if name == "random_forest" else {"boosting_iterations": estimator.get_booster().num_boosted_rounds()})
            candidates[name] = {"validation": evaluate(validation, predictions[name]), "duration_seconds": monotonic() - tick,
                                "inference_seconds": inference_seconds, "process_rss_bytes": process.memory_info().rss,
                                "tree_explainer": True, **tree_info}
            event("cross_validation.completed", model=name, folds=len(folds))
            event("model.training.completed", model=name, training_rows=len(train))
    for name, values in {
        "mean": np.full(len(validation), train[TARGET].mean()), "median": np.full(len(validation), train[TARGET].median()),
        "rule_baseline": validation.baseline_score.to_numpy(float),
    }.items():
        # Every candidate uses the exact same validation rows.
        if np.isfinite(values).all():
            candidates[name] = {"validation": evaluate(validation, values), "tree_explainer": False}
        else:
            candidates[name] = {"validation": None, "unavailable": "Rule score missing for a validation row."}

    def selection(name):
        metric = candidates[name]["validation"]
        ndcg = metric["ranking"]["ndcg_at_5"]
        return (-(ndcg if ndcg is not None else -1), metric["mae"]) if policy == "ndcg_at_5" else (metric["mae"],)
    winner = min(ALGORITHMS, key=selection)
    event("model.selected", model=winner, validation_policy=policy)
    checkpoint()
    raw_test = fitted[winner].predict(test)
    test_eval = evaluate(test, np.clip(raw_test, 0, 100))
    xgb = fitted["xgboost"]
    rounds = xgb["model"].get_booster().num_boosted_rounds()
    learning_history = []
    with threadpool_limits(limits=2):
        for name, frame in (("train", train), ("validation", validation)):
            transformed = xgb["prepare"].transform(frame)
            for step in sorted(set(np.linspace(1, rounds, min(20, rounds), dtype=int))):
                values = xgb["model"].predict(transformed, iteration_range=(0, int(step)))
                learning_history.append({"split": name, "iteration": int(step),
                                         "mae": float(np.mean(abs(frame[TARGET] - values)))})
        family_order = np.random.default_rng(options.seed).permutation(sorted(set(groups)))
        learning_curve = []
        for count in sorted({max(2, len(family_order) // 3), max(2, len(family_order) * 2 // 3), len(family_order)}):
            checkpoint()
            subset = train[groups.isin(family_order[:count])]
            settings = {key: value for key, value in hyperparameters[winner].items() if value is not None}
            model = make_pipeline(winner, options, settings).fit(subset, subset[TARGET])
            values = np.clip(model.predict(validation), 0, 100)
            learning_curve.append({"training_rows": len(subset), "families": count,
                                   "validation_mae": float(np.mean(abs(validation[TARGET] - values)))})
    disjoint = parts.get("dataset_disjoint_test")
    disjoint_eval = evaluate(disjoint, np.clip(fitted[winner].predict(disjoint), 0, 100)) if disjoint is not None else None
    event("evaluation.completed", test_rows=len(test), independent=readiness["independent_test"])
    model_id = uuid4()
    output = directory(directory(root, "models", True), str(model_id), True)
    for name, pipeline in fitted.items():
        path = output / f"{name}.joblib"
        joblib.dump(pipeline, path, compress=3)
        candidates[name]["artifact_bytes"] = path.stat().st_size
    path = output / "best_model.joblib"
    joblib.dump(fitted[winner], path, compress=3)
    joblib.dump(fitted[winner]["prepare"], output / "preprocessing_pipeline.joblib", compress=3)
    from .model_explain import global_importance
    importance, shap_sample = global_importance(fitted[winner], validation, options.seed)
    for name, pipeline in fitted.items():
        method = "random_forest_impurity" if name == "random_forest" else "xgboost_gain"
        features = pipeline["prepare"].get_feature_names_out()
        scores = pipeline["model"].feature_importances_
        rows = sorted(zip(features, scores, strict=True), key=lambda item: -float(item[1]))
        importance.setdefault(method, [{"feature": str(feature), "importance": float(value), "rank": index}
                                       for index, (feature, value) in enumerate(rows, 1)])
    results = {"comparison": candidates, "test": test_eval, "dataset_disjoint_test": disjoint_eval,
               "policy": policy, "selected": winner, "independent_test": readiness["independent_test"]}
    for filename, payload in {
        "evaluation": results, "validation_metrics": candidates, "test_metrics": test_eval,
        "ranking_metrics": test_eval["ranking"], "model_comparison": candidates, "cross_validation_results": cv_results,
        "optimization_history": trials, "best_hyperparameters": hyperparameters, "training_configuration": options.model_dump(),
        "hyperparameter_importance": trial_importance, "learning_curve": learning_curve, "xgboost_learning_history": learning_history,
        "global_importance": importance, "shap_sample": shap_sample,
        "preprocessing_report": {"columns": fitted[winner]["prepare"].get_feature_names_out().tolist(),
          "log_sizes": options.log_sizes, "medians": fitted[winner]["prepare"].imputer_.statistics_.tolist()},
        "feature_manifest": {"version": VERSION, "input_columns": COLUMNS},
        "test_predictions": {"actual": test[TARGET].tolist(), "predicted": np.clip(raw_test, 0, 100).tolist(),
                             "problem_type": test.problem_type.tolist(), "domain": test.domain.tolist()},
    }.items():
        write_json(output / f"{filename}.json", payload)
    write_csv(output / "optimization_trials.csv", [{**item, "parameters": json.dumps(item["parameters"])} for item in trials],
              ("model", "trial", "value", "state", "parameters"))
    record = {"model_id": str(model_id), "model_version": str(model_id), "algorithm": winner, "created_at": utc(),
              "feature_schema_version": VERSION, "input_columns": COLUMNS, "dataset_version": readiness["dataset_version"],
              "training_records": len(train), "training_label_sources": readiness["training_label_sources"],
              "readiness": "reviewed_evaluation" if readiness["independent_test"] else "experimental",
              "experimental_target": readiness.get("experimental_target"), "sha256": digest(path),
              "seed": options.seed, "selection_policy": policy, "hyperparameters": hyperparameters[winner],
              "resource_usage": {"rss_bytes_at_end": process.memory_info().rss, "native_threads": 2},
              "libraries": {name: version(name) for name in ("shap", "numpy", "scikit-learn", "xgboost", "joblib", "optuna")},
              "duration_seconds": monotonic() - started, "run_id": str(run_id)}
    write_json(output / "model_metadata.json", record)
    (output / "model_card.md").write_text(f"# DSPM model {model_id}\n\nAlgorithm {winner}. Readiness {record['readiness']}. Selection {policy}.\n\n"
        f"{record['experimental_target'] or 'Test families were held out from optimization.'}\n", encoding="utf-8")
    write_json(logs / "output.json", record)
    event("artifacts.saved", model_id=str(model_id))
    event("training.completed", model_id=str(model_id))
    return record
