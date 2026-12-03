"""Compare CPU candidates with fold-local preprocessing and optional seeded Optuna tuning."""
from dataclasses import dataclass
from time import monotonic

import numpy as np
import optuna
import pandas as pd
import psutil
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from .config import Cancelled, EngineError
from .data import CLASSIFICATION
from .evaluation import cluster
from .models import registry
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
    else:
        folds, splits = None, []
    primary = recommendations[0]["primary_metric"]
    candidates = []
    for recommendation in recommendations:
        checkpoint()
        name = recommendation["name"]
        spec = specs[name]
        initial = recommendation["parameters"]
        started = monotonic()
        trials = []

        def fit_score(params):
            checkpoint()
            if target is None:
                pipeline = build_pipeline(frame, request.preprocessing, task, spec.create(limits.seed, request.cluster_count, params), spec.scaling)
                pipeline.fit(frame)
                labels = pipeline.named_steps["model"].labels_
                metrics = cluster(pipeline[:-1].transform(frame), labels, limits.seed)
                return metrics[primary], metrics, pipeline, labels

            scores = []
            for train, validation in splits:
                checkpoint()
                pipeline = build_pipeline(frame, request.preprocessing, task, spec.create(limits.seed, request.cluster_count, params), spec.scaling)
                pipeline.fit(frame.iloc[train], target[train])
                predictions = pipeline.predict(frame.iloc[validation])
                score = (f1_score(target[validation], predictions, average="macro", zero_division=0)
                         if classification else root_mean_squared_error(target[validation], predictions))
                scores.append(float(score))
            return float(np.mean(scores)), {primary: float(np.mean(scores)), "fold_scores": scores, "folds": folds}, None, None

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

            study.optimize(objective, n_trials=limits.trials, n_jobs=1)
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
            "trials": trials,
        }
        candidates.append(Candidate(report, best[2] if valid else None, best[3] if valid else None))
        publish("candidate_finished", {"model": name, "status": report["status"], "score": report["score"],
                                       "parameters": chosen, "failure": report["failure"]})
    ranked = sorted(
        (candidate for candidate in candidates if candidate.report["status"] == "validated"),
        key=lambda candidate: candidate.report["score"] * (1 if primary == "rmse" else -1),
    )
    for index, candidate in enumerate(ranked, start=1):
        candidate.report["rank"] = index
    return candidates, ranked, primary
