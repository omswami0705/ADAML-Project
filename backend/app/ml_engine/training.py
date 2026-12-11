"""Compare CPU candidates with fold-local preprocessing and optional seeded Optuna tuning."""
from dataclasses import dataclass
from time import monotonic, process_time

import numpy as np
import optuna
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import adjusted_rand_score, f1_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from .acceptance import check
from .config import Cancelled, EngineError
from .data import CLASSIFICATION
from .evaluation import cluster
from .models import registry
from .pipeline_assessment import score as suitability, transformed
from .preprocessing import build_pipeline


@dataclass
class Candidate:
    report: dict
    pipeline: object = None
    labels: np.ndarray | None = None


def compare(frame, target, task, request, recommendations, checkpoint, publish):
    limits = request.limits
    specs = registry(task)
    classification = task in CLASSIFICATION
    if target is not None:
        groups = pd.util.hash_pandas_object(
            frame.drop(columns=request.preprocessing.drop_columns), index=False
        ).to_numpy()
        _, first = np.unique(groups, return_index=True)
        folds = min(limits.folds, len(first) // 4)
        if classification:
            folds = min(folds, int(np.bincount(target[first]).min()))
        if folds < 2:
            raise EngineError("Training data cannot support two cross-validation folds.")
        if len(first) < len(frame):
            splitter = StratifiedGroupKFold if classification else GroupKFold
        else:
            splitter = StratifiedKFold if classification else KFold
        cv = splitter(n_splits=folds, shuffle=True, random_state=limits.seed)
        splits = list(cv.split(frame, target, groups if len(first) < len(frame) else None))
        if any(np.intersect1d(groups[train], groups[validation]).size for train, validation in splits):
            raise EngineError("Development fold fitting would contain overlapping input groups.")
    else:
        folds, splits = None, []
        rng = np.random.default_rng(limits.seed)
        samples = [np.sort(rng.choice(len(frame), int(.8 * len(frame)), replace=False)) for _ in range(2)]
    primary = recommendations[0]["primary_metric"]
    baseline_scores = []
    for train, validation in splits:
        checkpoint()
        dummy = DummyClassifier(strategy="most_frequent") if classification else DummyRegressor(strategy="mean")
        dummy.fit(frame.iloc[train], target[train])
        predicted = dummy.predict(frame.iloc[validation])
        baseline_scores.append(float(f1_score(target[validation], predicted, average="macro", zero_division=0)
                                     if classification else root_mean_squared_error(target[validation], predicted)))
    baseline = float(np.mean(baseline_scores)) if baseline_scores else None
    candidates = []
    for recommendation in recommendations:
        checkpoint()
        name = recommendation["name"]
        spec = specs[name]
        initial = recommendation["parameters"]
        started = monotonic()
        cpu_started = process_time()
        optimization_seconds = None
        trials = []
        preprocessing = request.preprocessing
        if preprocessing.scaling == "auto":
            preprocessing = preprocessing.model_copy(update={"scaling": "robust" if spec.scaling == "standard" else spec.scaling})
        corrections = []

        def fit_score(params):
            checkpoint()
            if target is None:
                pipeline = build_pipeline(frame, preprocessing, task, spec.create(limits.seed, request.cluster_count, params), spec.scaling)
                pipeline.fit(frame)
                transformed(pipeline, frame)
                labels = pipeline.named_steps["model"].labels_
                metrics = cluster(pipeline[:-1].transform(frame), labels, limits.seed)
                return metrics[primary], metrics, pipeline, labels

            scores, training_scores = [], []
            for train, validation in splits:
                checkpoint()
                pipeline = build_pipeline(frame, preprocessing, task, spec.create(limits.seed, request.cluster_count, params), spec.scaling)
                pipeline.fit(frame.iloc[train], target[train])
                transformed(pipeline, frame.iloc[validation])
                predictions = pipeline.predict(frame.iloc[validation])
                if not np.isfinite(predictions).all():
                    raise ValueError("Nonfinite predictions.")
                score = (f1_score(target[validation], predictions, average="macro", zero_division=0)
                         if classification else root_mean_squared_error(target[validation], predictions))
                scores.append(float(score))
                train_predictions = pipeline.predict(frame.iloc[train])
                training_scores.append(float(f1_score(target[train], train_predictions, average="macro", zero_division=0)
                                             if classification else root_mean_squared_error(target[train], train_predictions)))
            validation_score = float(np.mean(scores))
            training_score = float(np.mean(training_scores))
            gap = training_score - validation_score if classification else validation_score - training_score
            return validation_score, {primary: validation_score, "fold_scores": scores, "folds": folds,
                                      "training_fold_scores": training_scores, "generalization_gap": gap}, None, None

        publish("candidate_started", {"model": name, "parameters": initial})
        best = None
        chosen = initial
        failure = None
        try:
            # Keep the baseline eligible even if every search trial fails.
            best = fit_score(initial)
        except Cancelled:
            raise
        except (ValueError, RuntimeError, TypeError, MemoryError) as error:
            failure = f"{type(error).__name__}: {error}" if isinstance(error, EngineError) else type(error).__name__

        if best is None and request.evaluation_policy == "correction" and request.preprocessing.scaling == "auto" and preprocessing.scaling != spec.scaling:
            previous = preprocessing
            preprocessing = request.preprocessing
            correction = {"parent_pipeline_id": name, "issue": failure, "agent": "data_engineering", "iteration": 1,
                          "before": previous.model_dump(), "after": preprocessing.model_dump()}
            try:
                best = fit_score(initial)
                correction["result"] = "re-evaluated"
                correction["validation_score"] = best[0]
            except Cancelled:
                raise
            except (ValueError, RuntimeError, TypeError, MemoryError) as error:
                correction["result"] = "unresolved"
                correction["error"] = type(error).__name__
            corrections.append(correction)
            publish("pipeline_corrected", {"model": name, **correction})

        if request.optimize and spec.search:
            study = optuna.create_study(
                direction="minimize" if primary == "rmse" else "maximize",
                sampler=optuna.samplers.RandomSampler(seed=limits.seed),
            )

            def objective(trial):
                nonlocal best, chosen
                params = initial | {
                    key: trial.suggest_categorical(key, values)
                    for key, values in spec.search.items() if key not in request.parameters.get(name, {})
                }
                try:
                    result = fit_score(params)
                except Cancelled:
                    raise
                except (ValueError, RuntimeError, TypeError, MemoryError) as error:
                    trial.set_user_attr("failure", type(error).__name__)
                    raise optuna.TrialPruned() from error
                value = result[0]
                if value is None or not np.isfinite(value):
                    trial.set_user_attr("failure", "Undefined validation metric")
                    raise optuna.TrialPruned()
                if best is None or best[0] is None or (value < best[0] if primary == "rmse" else value > best[0]):
                    best, chosen = result, params
                return value

            optimization_started = monotonic()
            study.optimize(objective, n_trials=limits.trials, n_jobs=1)
            optimization_seconds = monotonic() - optimization_started
            trials = [
                {"number": trial.number, "status": trial.state.name, "score": trial.value,
                 "parameters": trial.params, "failure": trial.user_attrs.get("failure")}
                for trial in study.trials
            ]

        valid = best is not None and best[0] is not None and np.isfinite(best[0])
        report = {
            "model": name, "status": "validated" if valid else "failed",
            "validation": best[1] if best else {}, "score": float(best[0]) if valid else None,
            "duration_seconds": monotonic() - started, "parameters": chosen,
            "process_rss_bytes": psutil.Process().memory_info().rss,
            "failure": None if valid else (failure or "Primary validation metric is undefined."),
            "trials": trials, "pipeline_id": name, "version": 1 + len(corrections),
            "preprocessing": preprocessing.model_dump(), "corrections": corrections,
            "rationale": recommendation.get("reason"), "baseline_fold_scores": baseline_scores,
            "checks": [check("development_execution", "Development evaluation completed", True,
                             failure if not valid else True, valid, agent="training")],
        }
        if valid and target is None:
            stability = []
            for indices in samples:
                checkpoint()
                subset = frame.iloc[indices]
                repeated = build_pipeline(subset, preprocessing, task,
                                          spec.create(limits.seed, request.cluster_count, chosen), spec.scaling)
                try:
                    repeated.fit(subset)
                    repeated_labels = repeated.named_steps["model"].labels_
                    if len(np.unique(repeated_labels[repeated_labels != -1])) >= 2:
                        stability.append(float(adjusted_rand_score(best[3][indices], repeated_labels)))
                except (ValueError, RuntimeError, TypeError, MemoryError):
                    continue
            report["validation"]["resampling_adjusted_rand"] = stability
        if valid and classification and request.evaluation_policy != "performance":
            gap = report["validation"]["generalization_gap"]
            # Require both a large train/validation gap and failure to meaningfully beat the development baseline.
            severe = gap >= .40 and report["score"] < baseline + .02
            report["checks"].append(check("severe_overfitting", "Avoid a large gap without baseline improvement",
                                          {"gap_below": .40, "or_validation_at_least": baseline + .02},
                                          {"gap": gap, "validation": report["score"]}, not severe))
            if severe:
                report.update(status="failed", failure="Severe overfitting on development folds.")
                valid = False
        report["duration_seconds"] = monotonic() - started
        report["resource_measurements"] = {
            "elapsed_seconds": report["duration_seconds"], "cpu_seconds": process_time() - cpu_started,
            "optimization_seconds": optimization_seconds, "trial_count": len(trials),
            "process_peak_working_set_bytes_so_far": getattr(psutil.Process().memory_info(), "peak_wset", None),
        }
        if valid:
            report["suitability"] = suitability(report, primary, baseline, limits.timeout_seconds)
        candidates.append(Candidate(report, best[2] if valid else None, best[3] if valid else None))
        publish("candidate_finished", {"model": name, "status": report["status"], "score": report["score"],
                                       "parameters": chosen, "failure": report["failure"]})
    ranked = sorted(
        (candidate for candidate in candidates if candidate.report["status"] == "validated"),
        key=lambda candidate: (
            candidate.report["score"] * (1 if primary == "rmse" else -1)
            if request.evaluation_policy == "performance" else -candidate.report["suitability"]["score"]
        ),
    )
    for index, candidate in enumerate(ranked, start=1):
        candidate.report["rank"] = index
    return candidates, ranked, primary
