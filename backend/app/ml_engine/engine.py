"""Run local training, emit ADAML traces, and publish genuine evaluation and model artifacts."""
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import monotonic, perf_counter, sleep
from uuid import UUID, uuid4

import joblib
import numpy as np
import pandas as pd
import psutil
from pydantic import BaseModel, JsonValue
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

from ..agents.base import AgentName
from ..schemas.project import ProblemType
from ..tracing.writer import Artifact, TraceEvent, TraceWriter
from .config import AcceptanceFailure, EngineError, Preprocessing, Request
from .data import CLASSIFICATION, clean_json, load_csv, profile, validate
from .evaluation import classify, cluster, cluster_charts, regress
from .models import recommend, registry
from .acceptance import acceptance_checks, check
from .pipeline_assessment import criteria, split_evidence, transformed
from .preprocessing import build_pipeline, feature_report, validate_columns
from .resources import enforce, snapshot
from .training import compare


class TracePayload(BaseModel):
    details: dict[str, JsonValue]


def write_json(destination: Path, payload) -> None:
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(clean_json(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(temporary, destination)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 3:
                    raise
                sleep(0.025 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def inspect(request: Request, action: str, workspace: Path):
    frame, info = load_csv(request.dataset, request.limits)
    validation = validate(frame, request)
    if action == "validate":
        return validation
    if action == "profile":
        return profile(frame, info, request)
    if not validation.valid:
        raise EngineError(" ".join(validation.errors))
    task = validation.detection.problem_type
    features = frame.drop(columns=[request.target] if request.target else [])
    resources = snapshot(workspace)
    enforce(features, request, resources)
    development, target, *_ = split(frame, task, request)
    return recommend(task, development, request, resources, imbalanced(task, target))


def imbalanced(task, target):
    if task not in CLASSIFICATION:
        return False
    _, counts = np.unique(target, return_counts=True)
    return counts.max() > 4 * counts.min()


def split(frame, task, request):
    remove = request.preprocessing.drop_duplicates
    dataset = frame.drop_duplicates().copy() if remove else frame.copy()
    if len(dataset) < 12:
        raise EngineError("Fewer than 12 rows remain after duplicate handling.")
    features = dataset.drop(columns=[request.target] if request.target else [])
    if task == ProblemType.CLUSTERING:
        if request.preprocessing.remove_outliers:
            raise EngineError("Clustering supports outlier clipping. Row removal requires supervised training.")
        validate_columns(features, request.preprocessing)
        fingerprints = pd.util.hash_pandas_object(
            features.drop(columns=request.preprocessing.drop_columns), index=False
        ).to_numpy()
        groups = np.unique(fingerprints)
        if len(groups) < 12:
            raise EngineError("Clustering requires enough distinct rows for independent evaluation.")
        training, testing = train_test_split(
            groups, test_size=max(3, int(np.ceil(.2 * len(groups)))),
            random_state=request.limits.seed,
        )
        return features.iloc[np.isin(fingerprints, training)], None, features.iloc[np.isin(fingerprints, testing)], None, None, len(dataset)
    target = dataset[request.target]
    validate_columns(features, request.preprocessing)
    # Keep identical input rows in one partition, including when duplicates are retained.
    fingerprints = pd.util.hash_pandas_object(
        features.drop(columns=request.preprocessing.drop_columns), index=False
    ).to_numpy()
    _, group_index, member_of = np.unique(fingerprints, return_index=True, return_inverse=True)
    classification = task in CLASSIFICATION
    encoder = LabelEncoder().fit(target) if classification else None
    values = encoder.transform(target) if encoder else target.to_numpy(dtype=float)
    group_targets = values[group_index]
    if classification and np.any(group_targets[member_of] != values):
        raise EngineError("Identical inputs have conflicting class labels. Resolve those records before training.")
    test_count = max(2, int(np.ceil(len(group_index) * 0.2)), len(encoder.classes_) if encoder else 2)
    try:
        train_groups, test_groups = train_test_split(
            np.arange(len(group_index)), test_size=test_count, random_state=request.limits.seed,
            stratify=group_targets if classification else None,
        )
    except ValueError as error:
        raise EngineError("Insufficient distinct samples to create a valid holdout split.") from error
    training = np.flatnonzero(np.isin(member_of, train_groups))
    testing = np.flatnonzero(np.isin(member_of, test_groups))
    if classification:
        train_counts = np.unique(values[training], return_counts=True)[1]
        if len(train_counts) != len(encoder.classes_) or min(train_counts) < 2 or len(np.unique(values[testing])) != len(encoder.classes_):
            raise EngineError("Provide more examples per class for training and holdout.")
    return features.iloc[training], values[training], features.iloc[testing], values[testing], encoder, len(dataset)


def run(request: Request, workspace: Path, run_id: UUID | None = None, checkpoint=lambda: None, progress=lambda event: None):
    """Execute an isolated run. The API and CLI use RunManager for hard deadlines."""
    run_id = run_id or uuid4()
    writer = TraceWriter(workspace, run_id)
    output = writer.directory
    started = monotonic()
    stage = AgentName.ENGINEERING
    stage_started = started
    thread_limit = max(1, min(request.limits.threads, os.cpu_count() or 1))
    settings = request.model_dump(mode="json", exclude={"dataset"})

    def publish(operation, details, error=None, warnings=None, decision=None):
        event = TraceEvent(
            agent=stage, operation=operation, input_source="local_csv" if stage == AgentName.ENGINEERING else "ml_engine",
            output_destination=f"runs/{run_id}", duration_ms=(monotonic() - stage_started) * 1000,
            tool={AgentName.ENGINEERING: "pandas", AgentName.SELECTION: "recommend",
                  AgentName.TRAINING: "scikit-learn/optuna", AgentName.EVALUATION: "scikit-learn.metrics"}[stage],
            tool_result=clean_json(details), error=error, warnings=warnings or [],
            decision_summary=decision,
        )
        writer.record(event)
        progress({"type": "ml_progress", "run_id": str(run_id), "agent": stage.value, "operation": operation, "details": clean_json(details)})

    def enter(agent, details):
        nonlocal stage, stage_started
        checkpoint()
        stage = agent
        stage_started = monotonic()
        writer.artifact(stage, Artifact.INPUT, TracePayload(details=clean_json(details)))
        publish("started", {"parameter_keys": list(details)})

    def finish(details):
        writer.artifact(stage, Artifact.OUTPUT, TracePayload(details=clean_json(details)))
        publish("finished", details)

    try:
        with threadpool_limits(limits=thread_limit):
            enter(AgentName.ENGINEERING, {"source": "local_csv", "settings": settings})
            frame, info = load_csv(request.dataset, request.limits)
            validation = validate(frame, request)
            publish("dataset_validated", {"valid": validation.valid, "warning_count": len(validation.warnings)},
                    warnings=["See dataset_profile.json for validation findings."] if validation.warnings else None)
            write_json(output / "dataset_profile.json", {
                **profile(frame, info, request), "validation": validation.model_dump(mode="json"),
            })
            if not validation.valid:
                raise EngineError(" ".join(validation.errors))
            task = validation.detection.problem_type
            train, y_train, test, y_test, encoder, usable_rows = split(frame, task, request)
            validate_columns(train, request.preprocessing)
            resources = snapshot(workspace)
            enforce(frame.drop(columns=[request.target] if request.target else []), request, resources)
            features = {"rows": len(frame), "training_rows": len(train), "holdout_rows": len(test) if test is not None else 0}
            finish(features)

            enter(AgentName.SELECTION, {"task": task, "resources": resources, **features})
            recommendations = recommend(task, train, request, resources,
                                        imbalanced(task, y_train))
            write_json(output / "model_recommendations.json", recommendations)
            finish({"candidates": [item["name"] for item in recommendations]})

            policy = criteria(task, request, recommendations[0]["primary_metric"])
            partitions = split_evidence(train, test, request)
            with request.dataset.open("rb") as dataset_stream:
                partitions["dataset_sha256"] = hashlib.file_digest(dataset_stream, "sha256").hexdigest()
            write_json(output / "pipeline_acceptance.json", policy)
            write_json(output / "pipeline_split.json", partitions)
            if request.target in train.columns or partitions["overlap"]:
                write_json(output / "pipeline_validation.json", {"decision": "rejected", "policy": policy,
                    "partitions": partitions, "checks": [
                        check("target_exclusion", "Target excluded from inputs", True, request.target not in train.columns,
                              request.target not in train.columns, agent="data_engineering"),
                        check("partition_overlap", "Partition overlap", 0, partitions["overlap"],
                              partitions["overlap"] == 0, agent="data_engineering"),
                    ]})
                raise EngineError("Pipeline rejected because target or sample leakage was detected.")

            enter(AgentName.TRAINING, {"limits": request.limits.model_dump(), "optimize": request.optimize})
            candidates, ranked, primary = compare(train, y_train, task, request, recommendations, checkpoint, publish)
            specs = registry(task)
            winner = None
            for candidate in ranked:
                checkpoint()
                name = candidate.report["model"]
                specification = specs[name]
                pipeline = candidate.pipeline
                selected_preprocessing = Preprocessing.model_validate(candidate.report["preprocessing"])
                if y_train is not None:
                    try:
                        pipeline = build_pipeline(
                            train, selected_preprocessing, task,
                            specification.create(request.limits.seed, request.cluster_count, candidate.report["parameters"]),
                            specification.scaling,
                        )
                        pipeline.fit(train, y_train)
                        transformed(pipeline, train)
                    except (ValueError, RuntimeError, TypeError, MemoryError) as error:
                        candidate.report.update(status="refit_failed", failure=type(error).__name__)
                        publish("refit_failed", {"model": name}, error=type(error).__name__)
                        continue
                winner = candidate
                break
            ranked = [candidate for candidate in ranked if candidate.report["status"] == "validated"]
            for rank, candidate in enumerate(ranked, start=1):
                candidate.report["rank"] = rank
            for candidate in candidates:
                report = candidate.report
                report["eligible"] = report["status"] == "validated"
                report["selected"] = candidate is winner
                if report["eligible"]:
                    report["selection_reason"] = ("Highest-ranked eligible pipeline" if report["selected"]
                                                  else "Another eligible pipeline ranked higher")
                else:
                    report["rank"] = None
                    report["selection_reason"] = report["failure"]
            write_json(output / "model_comparison.json", [candidate.report for candidate in candidates])
            if winner is None:
                write_json(output / "pipeline_validation.json", {"decision": "rejected", "policy": policy,
                    "partitions": partitions, "checks": [
                        check("eligible_pipeline", "A pipeline is eligible for final evaluation", True, False, False,
                              agent="training", action="Review candidate failures in model_comparison.json."),
                    ]})
                raise EngineError("No candidate produced a valid fitted model. See model_comparison.json.")
            rationale = ("Best primary development metric" if request.evaluation_policy == "performance"
                         else "Highest pipeline suitability score among candidates that passed development checks and refit")
            publish("model_selected", {"model": name, "rank": winner.report["rank"]}, decision=rationale)
            elapsed = monotonic() - started
            write_json(output / "training_report.json", {
                "primary_metric": primary, "validation_score": winner.report["score"],
                "selected_model": name, "selection_reason": rationale,
                "resources": resources, "threads": thread_limit, "duration_seconds": elapsed,
            })
            finish({"selected_model": name, "primary_metric": primary, "score": winner.report["score"]})

            enter(AgentName.EVALUATION, {"selected_model": name, "holdout_rows": features["holdout_rows"]})
            artifacts = output / "artifacts"
            artifacts.mkdir(exist_ok=True)
            checkpoint()
            if encoder is not None:
                pipeline.label_encoder_ = encoder
            fitted_artifact = artifacts / ("best_model.joblib" if specification.predicts else "cluster_preprocessor.joblib")
            temporary_model = fitted_artifact.with_suffix(".tmp")
            prediction_probe_seconds = None
            if specification.predicts:
                try:
                    joblib.dump(pipeline, temporary_model, compress=3)
                    loaded = joblib.load(temporary_model)
                    probe = train.iloc[:8]
                    latency_start = perf_counter()
                    expected = pipeline.predict(probe)
                    prediction_probe_seconds = perf_counter() - latency_start
                    if not np.array_equal(loaded.predict(probe), expected):
                        raise EngineError("Saved model failed prediction consistency verification.")
                except Exception as error:
                    write_json(output / "pipeline_validation.json", {"decision": "rejected",
                        "holdout_consumed": False, "checks": [
                            check("serialization", "Reloaded predictions match", True, type(error).__name__,
                                  False, agent="training"),
                        ]})
                    raise EngineError("Model serialization or reload verification failed.") from error
            else:
                joblib.dump(pipeline[:-1], temporary_model, compress=3)
            memory = psutil.Process().memory_info()
            write_json(output / "resource_measurements.json", {
                "peak_working_set_bytes": getattr(memory, "peak_wset", None),
                "rss_bytes": memory.rss, "prediction_probe_seconds": prediction_probe_seconds,
                "prediction_rows_per_second": min(8, len(train)) / prediction_probe_seconds if prediction_probe_seconds else None,
                "serialized_artifact_bytes": temporary_model.stat().st_size,
                "prediction_probe_rows": min(8, len(train)) if specification.predicts else None,
            })
            write_json(output / "pipeline_validation.json", {
                "decision": "final_evaluation_started", "policy": policy, "partitions": partitions,
                "selected_pipeline": winner.report["pipeline_id"], "selected_preprocessing": winner.report["preprocessing"],
                "holdout_consumed": True,
            })
            if task in CLASSIFICATION:
                predictions = encoder.transform(pipeline.predict(test))
                probabilities = pipeline.predict_proba(test) if hasattr(pipeline, "predict_proba") else None
                metrics, charts = classify(y_test, predictions, probabilities, encoder.classes_)
                expected, actual = encoder.inverse_transform(y_test), encoder.inverse_transform(predictions)
                pd.DataFrame({"row": test.index, "actual": expected, "predicted": actual}).to_csv(artifacts / "predictions.csv", index=False)
            elif task == ProblemType.REGRESSION:
                predictions = pipeline.predict(test)
                metrics, charts = regress(y_test, predictions)
                pd.DataFrame({"row": test.index, "actual": y_test, "predicted": predictions}).to_csv(artifacts / "predictions.csv", index=False)
            else:
                features_test = pipeline[:-1].transform(test)
                if specification.predicts:
                    labels = pipeline.predict(test)
                    method = "frozen_model_prediction"
                else:
                    estimator = specification.create(request.limits.seed, request.cluster_count, winner.report["parameters"])
                    labels = estimator.fit_predict(features_test)
                    method = "independent_replication_with_frozen_preprocessor"
                metrics = cluster(features_test, labels, request.limits.seed)
                charts = cluster_charts(features_test, labels)
                pd.DataFrame({"row": test.index, "cluster": labels}).to_csv(artifacts / "cluster_assignments.csv", index=False)
            evaluation = {"split": "holdout" if test is not None else "in_sample", "metrics": metrics}
            if task == ProblemType.CLUSTERING:
                evaluation["method"] = method
            write_json(output / "evaluation_report.json", evaluation)
            checks = [
                check("target_exclusion", "Target excluded from inputs", True, request.target not in train.columns,
                      request.target not in train.columns, agent="data_engineering"),
                check("partition_overlap", "Partition overlap", 0, partitions["overlap"],
                      partitions["overlap"] == 0 if test is not None else None, agent="data_engineering"),
                check("finite_development_transforms", "Finite transformed features", True, True, True),
                check("final_holdout", "Final holdout evaluated", True, test is not None, True if test is not None else None),
                *acceptance_checks(request.acceptance, metrics),
            ]
            assessment = {
                "policy": policy, "partitions": partitions, "selected_pipeline": winner.report["pipeline_id"],
                "selection_reason": rationale, "selected_preprocessing": winner.report["preprocessing"],
                "selected_parameters": winner.report["parameters"], "selected_rank": winner.report["rank"],
                "suitability": winner.report["suitability"], "evaluation": evaluation, "checks": checks,
                "holdout_consumed": test is not None,
            }
            if any(item["status"] == "FAIL" for item in checks):
                write_json(output / "pipeline_validation.json", {**assessment, "decision": "rejected"})
                raise AcceptanceFailure("The final pipeline failed a required acceptance check. See pipeline_validation.json.")

            charts["development_fold_comparison"] = [{
                "model": item.report["model"], "validation": item.report["validation"].get("fold_scores", []),
                "training": item.report["validation"].get("training_fold_scores", []),
                "baseline": item.report["baseline_fold_scores"],
            } for item in candidates if item.report["validation"].get("fold_scores")]
            charts["optimization_trials"] = [{
                "model": item.report["model"], "trials": item.report["trials"],
            } for item in candidates if item.report["trials"]]
            charts["pipeline_suitability"] = {
                "type": "bar", "x": [item.report["model"] for item in ranked],
                "y": [item.report["suitability"]["score"] for item in ranked],
            }
            charts["pipeline_runtime"] = {
                "type": "bar", "x": [item.report["model"] for item in candidates],
                "y": [item.report["duration_seconds"] for item in candidates],
            }
            charts["model_comparison"] = {
                "type": "bar", "x": [item.report["model"] for item in ranked],
                "y": [item.report["score"] for item in ranked], "metric": primary,
            }
            write_json(output / "visualizations.json", charts)
            write_json(output / "feature_report.json", feature_report(pipeline, train))
            write_json(output / "preprocessing_report.json", {
                "options": selected_preprocessing.model_dump(), "duplicates_removed": len(frame) - usable_rows,
                "training_outliers_removed": pipeline.removed_outliers_,
                "effective_numeric_scaling": specification.scaling if selected_preprocessing.scaling == "auto" else selected_preprocessing.scaling,
                "correlation_threshold": 0.95, "correlated_training_features": correlated_features(train),
            })
            metadata = {
                "algorithm": name, "problem_type": task, "target": request.target,
                "input_features": {key: str(value) for key, value in train.dtypes.items()},
                "hyperparameters": winner.report["parameters"], "evaluation": evaluation,
                "seed": request.limits.seed, "training_seconds": elapsed,
                "library_versions": {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "scipy", "xgboost", "joblib")},
                "supports_prediction": specification.predicts,
                "class_labels": clean_json(encoder.classes_) if encoder is not None else None,
                "prediction_limitation": None if specification.predicts else "This algorithm only assigns clusters to fitted rows.",
            }
            write_json(output / "model_metadata.json", metadata)
            os.replace(temporary_model, fitted_artifact)
            checks.append(check("serialization", "Reloaded predictions match", True, specification.predicts,
                                True if specification.predicts else None, agent="training"))
            write_json(output / "pipeline_validation.json", {**assessment, "decision": "approved"})
            finish({"split": evaluation["split"], "artifact_count": len(list(artifacts.iterdir()))})
            return {"run_id": str(run_id), "selected_model": name, "evaluation": evaluation}
    except Exception as error:
        publish("failed", {}, error=type(error).__name__)
        raise


def correlated_features(frame):
    pairs = []
    correlation = frame.select_dtypes(include="number").iloc[:, :30].replace([np.inf, -np.inf], np.nan).corr()
    for index, name in enumerate(correlation):
        for other in correlation.columns[:index]:
            value = correlation.at[name, other]
            if abs(value) >= 0.95:
                pairs.append({"features": [name, other], "correlation": value})
    return pairs
