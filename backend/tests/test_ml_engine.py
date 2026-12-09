"""Exercise CSV ingestion, leakage controls and all ADAML model families on local sample data."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, make_blobs

from backend.app.ml_engine.config import EngineError, Limits, Preprocessing, Request
from backend.app.ml_engine.data import detect, load_csv, profile, validate
from backend.app.ml_engine.engine import inspect, run, split
from backend.app.ml_engine.models import CLASSIFIERS, CLUSTERERS, REGRESSORS
from backend.app.ml_engine.preprocessing import PrepareColumns
from backend.app.schemas.project import ProblemType


def dataset(path, task):
    if task == ProblemType.CLUSTERING:
        values, _ = make_blobs(n_samples=100, centers=3, cluster_std=0.25, random_state=42)
        frame = pd.DataFrame(values, columns=["x", "y"])
    else:
        loader = {
            ProblemType.BINARY: load_breast_cancer,
            ProblemType.MULTICLASS: load_iris,
            ProblemType.REGRESSION: load_diabetes,
        }[task]
        frame = loader(as_frame=True).frame
        if task != ProblemType.REGRESSION:
            frame["target"] = frame["target"].map(lambda item: f"class-{item}")
    frame.to_csv(path, index=False)
    return frame


@pytest.mark.parametrize("text", ["", "a,b\n1,2,3\n", "a,a\n1,2\n", "a,b\n\"bad"])
def test_invalid_csv(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(EngineError):
        load_csv(path, Limits())


def test_delimiter_encoding_limits_and_profile(tmp_path):
    path = tmp_path / "accent.csv"
    path.write_text("é;value;target\ncat;1;yes\ncat;1;yes\n;2;no\n", encoding="cp1252")
    frame, info = load_csv(path, Limits())
    assert info["columns"] == ["é", "value", "target"]
    assert info["encoding"] == "cp1252"
    request = Request(dataset=path, target="target")
    stats = profile(frame, info, request)
    assert stats["duplicates"] == 1 and stats["missing"]["é"] == 1
    assert stats["numerical"]["value"]["median"] == 1
    assert stats["target_distribution"] == {"yes": 2, "no": 1}
    assert detect(frame, request).problem_type == ProblemType.BINARY
    assert detect(frame, Request(dataset=path)).clarification_required
    assert not validate(frame, request).valid
    with pytest.raises(EngineError, match="column limit"):
        load_csv(path, Limits(max_columns=2))


@pytest.mark.parametrize(("task", "models", "metric"), [
    (ProblemType.BINARY, ["logistic_regression", "xgboost_classifier"], "f1_macro"),
    (ProblemType.MULTICLASS, ["decision_tree_classifier", "gaussian_nb"], "f1_macro"),
    (ProblemType.REGRESSION, ["ridge", "xgboost_regressor"], "rmse"),
    (ProblemType.CLUSTERING, ["kmeans", "dbscan"], "silhouette"),
])
def test_real_training_and_reports(tmp_path, task, models, metric):
    path = tmp_path / "data.csv"
    frame = dataset(path, task)
    target = None if task == ProblemType.CLUSTERING else "target"
    request = Request(dataset=path, problem_type=task, target=target, models=models)
    assert len(inspect(request, "recommend", tmp_path)) == 2
    result = run(request, tmp_path)
    scores = result["evaluation"]["metrics"]
    print(f"{task.value}: {result['selected_model']} {metric}={scores[metric]:.6f}")
    assert scores[metric] > 0
    if metric == "f1_macro":
        assert scores[metric] > 0.8
    if metric == "rmse":
        assert scores[metric] < 80
    if metric == "silhouette":
        assert scores[metric] > 0.8
    directory = tmp_path / "runs" / result["run_id"]
    assert (directory / "pipeline_validation.json").is_file()
    assert (directory / "pipeline_split.json").is_file()
    comparisons = json.loads((directory / "model_comparison.json").read_text())
    assert sum(candidate["status"] == "validated" for candidate in comparisons) == 2
    assert sorted(candidate["rank"] for candidate in comparisons) == [1, 2]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    assert {event["agent"] for event in events} == {"data_engineering", "model_selection", "training", "evaluation"}
    assert all(event["duration_ms"] >= 0 and event["tool"] for event in events)
    assert (directory / "visualizations.json").is_file()
    metadata = json.loads((directory / "model_metadata.json").read_text())
    if target is not None:
        pipeline = joblib.load(directory / "artifacts/best_model.joblib")
        new = frame.drop(columns=target).head()
        assert len(pipeline.predict(new)) == len(new)
        if metric == "f1_macro":
            assert all(label.startswith("class-") for label in pipeline.predict(new))
        assert result["evaluation"]["split"] == "holdout"
        assert (directory / "artifacts/predictions.csv").is_file()
    else:
        assert (directory / "artifacts/cluster_assignments.csv").is_file()
        assert (directory / "artifacts/best_model.joblib").exists() == metadata["supports_prediction"]


def test_preprocessing_fold_boundaries_optuna_and_unseen_categories(tmp_path, monkeypatch):
    path = tmp_path / "mixed.csv"
    values = np.arange(96)
    frame = pd.DataFrame({
        "amount": np.where(values % 11 == 0, np.nan, values),
        "category": np.where(values % 2 == 0, "even", "odd"),
        "rating": np.where(values % 3 == 0, "low", "high"),
        "date": pd.date_range("2024-01-01", periods=len(values)).astype(str),
        "constant": 3, "row_id": values, "target": np.where(values % 2 == 0, "A", "B"),
    })
    pd.concat([frame, frame.iloc[[3]]]).to_csv(path, index=False)
    request = Request(dataset=path, problem_type=ProblemType.BINARY, target="target",
                      models=["logistic_regression"], optimize=True, limits=Limits(trials=2),
                      preprocessing=Preprocessing(drop_columns=["row_id"], date_columns=["date"],
                          ordinal_categories={"rating": ["low", "high"]}, select_k=3,
                          scaling="robust", clip_outliers=True))
    loaded, _ = load_csv(path, request.limits)
    train, _, holdout, _, _, _ = split(loaded, ProblemType.BINARY, request)
    original = PrepareColumns.fit
    records = []

    def audited_fit(self, inputs, y=None):
        assert set(inputs.index).isdisjoint(holdout.index)
        assert "target" not in inputs
        records.append(len(inputs))
        return original(self, inputs, y)

    monkeypatch.setattr(PrepareColumns, "fit", audited_fit)
    result = run(request, tmp_path)
    assert len(records) == 10 and records[-1] == len(train) and max(records[:-1]) < len(train)
    directory = tmp_path / "runs" / result["run_id"]
    assert (directory / "pipeline_validation.json").is_file()
    assert (directory / "pipeline_split.json").is_file()
    comparison = json.loads((directory / "model_comparison.json").read_text())
    assert len(comparison[0]["trials"]) == 2
    assert all(trial["status"] == "COMPLETE" for trial in comparison[0]["trials"])
    features = json.loads((directory / "feature_report.json").read_text())
    assert features["final_feature_count"] == 3 and "constant" in features["constant_or_empty"]
    preprocess = json.loads((directory / "preprocessing_report.json").read_text())
    assert preprocess["duplicates_removed"] == 1
    pipeline = joblib.load(directory / "artifacts/best_model.joblib")
    new = frame.drop(columns="target").iloc[:2].assign(category="unseen", rating="unseen", amount=np.nan)
    assert len(pipeline.predict(new)) == 2


@pytest.mark.parametrize(("task", "models"), [
    (ProblemType.BINARY, list(CLASSIFIERS)),
    (ProblemType.REGRESSION, list(REGRESSORS)),
    (ProblemType.CLUSTERING, list(CLUSTERERS)),
])
def test_every_registered_estimator_can_train(task, models, tmp_path):
    from threadpoolctl import threadpool_limits
    from backend.app.ml_engine.models import registry
    from backend.app.ml_engine.preprocessing import build_pipeline

    path = tmp_path / "registry.csv"
    dataset(path, task)
    frame, _ = load_csv(path, Limits())
    target = None if task == ProblemType.CLUSTERING else "target"
    request = Request(dataset=path, problem_type=task, target=target)
    features, labels, _, _, _, _ = split(frame, task, request)
    with threadpool_limits(limits=1):
        for name in models:
            spec = registry(task)[name]
            pipeline = build_pipeline(features, request.preprocessing, task, spec.create(42, 3, {}), spec.scaling)
            pipeline.fit(features, labels)
            if spec.predicts:
                assert len(pipeline.predict(features.iloc[:3])) == 3
            else:
                assert len(pipeline.named_steps["model"].labels_) == len(features)


def test_undefined_clustering_and_failed_candidate_recovery(tmp_path):
    path = tmp_path / "blobs.csv"
    dataset(path, ProblemType.CLUSTERING)
    base = Request(dataset=path, problem_type=ProblemType.CLUSTERING, models=["dbscan", "kmeans"],
                   parameters={"dbscan": {"eps": 0.25, "min_samples": 8}})
    from backend.app.ml_engine.evaluation import cluster
    noise = cluster(np.zeros((12, 2)), np.full(12, -1), 42)
    assert noise["silhouette"] is None and noise["noise_percentage"] == 100
    bad = base.model_copy(update={"cluster_count": 30, "dataset": tmp_path / "small.csv"})
    pd.read_csv(path).head(25).to_csv(bad.dataset, index=False)
    with pytest.raises(EngineError, match="No candidate"):
        run(bad.model_copy(update={"models": ["kmeans"], "parameters": {}}), tmp_path)
    recovered = run(bad.model_copy(update={
        "models": ["kmeans", "dbscan"], "parameters": {"dbscan": {"eps": 1.0, "min_samples": 3}},
    }), tmp_path)
    directory = tmp_path / "runs" / recovered["run_id"]
    assert recovered["selected_model"] == "dbscan"
    assert not (directory / "artifacts/best_model.joblib").exists()


def test_configured_resource_budget(tmp_path):
    path = tmp_path / "wide.csv"
    frame = pd.DataFrame({f"col{i}": [f"value{x % 32}" for x in range(200)] for i in range(20)})
    frame.to_csv(path, index=False)
    request = Request(dataset=path, problem_type=ProblemType.CLUSTERING, limits=Limits(max_memory_mb=1))
    with pytest.raises(EngineError, match="memory exceeds"):
        inspect(request, "recommend", tmp_path)


def test_pipeline_assessment_rejects_invalid_transforms_and_scores_available_evidence():
    from backend.app.ml_engine.pipeline_assessment import score, transformed

    class BrokenPipeline:
        def __getitem__(self, key):
            return self

        def transform(self, frame):
            return np.full((len(frame), 1), np.nan)

    with pytest.raises(ValueError, match="Nonfinite"):
        transformed(BrokenPipeline(), [1, 2])
    result = score({"score": .5, "validation": {}, "duration_seconds": 2, "model": "kmeans"},
                   "silhouette", None, 20)
    assert result["components"]["generalization"] is None
    assert result["score"] == pytest.approx(sum(result["contributions"].values()))
    assert 0 < result["score"] <= 100


def test_explicit_holdout_requirement_rejects_pipeline(tmp_path):
    from sklearn.datasets import load_iris
    from backend.app.ml_engine.acceptance import from_prompt
    from backend.app.ml_engine.config import AcceptanceFailure

    dataset = tmp_path / "iris.csv"
    load_iris(as_frame=True).frame.to_csv(dataset, index=False)
    request = Request(dataset=dataset, target="target", problem_type="multiclass_classification",
                      models=["decision_tree_classifier"], acceptance=from_prompt("Accuracy at least 100%"))
    with pytest.raises(AcceptanceFailure):
        run(request, tmp_path)
    report = next(tmp_path.glob("runs/*/pipeline_validation.json"))
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["decision"] == "rejected" and result["holdout_consumed"]
    assert not (report.parent / "artifacts/best_model.joblib").exists()


def test_controlled_scaling_fault_is_corrected_and_reevaluated(tmp_path, monkeypatch):
    from sklearn.datasets import load_iris
    from backend.app.ml_engine import training

    source = tmp_path / "iris.csv"
    load_iris(as_frame=True).frame.to_csv(source, index=False)
    build = training.build_pipeline

    def fail_robust(frame, preprocessing, *args):
        if preprocessing.scaling == "robust":
            raise ValueError("Controlled scaling failure")
        return build(frame, preprocessing, *args)

    monkeypatch.setattr(training, "build_pipeline", fail_robust)
    result = run(Request(dataset=source, target="target", problem_type="multiclass_classification",
                         models=["logistic_regression"]), tmp_path)
    report = tmp_path / "runs" / result["run_id"] / "model_comparison.json"
    [candidate] = json.loads(report.read_text(encoding="utf-8"))
    [correction] = candidate["corrections"]
    assert correction["before"]["scaling"] == "robust"
    assert correction["after"]["scaling"] == "auto"
    assert correction["validation_score"] == candidate["score"]
    assert candidate["status"] == "validated"
