"""Verify safety gates against controlled EPEOF faults without changing production input."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from backend.app.ml_engine.config import EngineError, MetricConstraint, Preprocessing, Request
from backend.app.ml_engine.engine import run, split
from backend.app.schemas.project import ProblemType
from backend.tests.test_ml_engine import dataset


def test_fault_injection_missing_values_and_unknown_categories(tmp_path):
    path = tmp_path / "fault.csv"
    frame = dataset(path, ProblemType.MULTICLASS)
    frame["category"] = "known"
    frame.loc[::12, frame.columns[0]] = np.nan
    frame.loc[::13, "category"] = None
    frame.to_csv(path, index=False)
    result = run(Request(dataset=path, problem_type=ProblemType.MULTICLASS, target="target"), tmp_path)
    import joblib
    artifact = tmp_path / "runs" / result["run_id"] / "artifacts" / "best_model.joblib"
    estimator = joblib.load(artifact)
    held = frame.iloc[:5].assign(category="never seen during training")
    assert len(estimator.predict(held)) == len(held)


def test_fault_injection_explicit_target_used_as_input(tmp_path):
    path = tmp_path / "fault.csv"
    dataset(path, ProblemType.MULTICLASS)
    options = Preprocessing(ordinal_categories={"target": ["class-0", "class-1", "class-2"]})
    with pytest.raises(EngineError, match="missing input columns"):
        run(Request(dataset=path, problem_type=ProblemType.MULTICLASS, target="target", preprocessing=options), tmp_path)
    assert not list(tmp_path.rglob("best_model.joblib"))


def test_fault_injection_overlapping_rows_stay_in_one_partition(tmp_path):
    path = tmp_path / "fault.csv"
    frame = dataset(path, ProblemType.MULTICLASS)
    frame = pd.concat([frame, frame.iloc[:15]], ignore_index=True)
    request = Request(dataset=path, target="target", preprocessing=Preprocessing(drop_duplicates=False))
    development, _, holdout, *_ = split(frame, ProblemType.MULTICLASS, request)
    development_hashes = set(pd.util.hash_pandas_object(development, index=False))
    holdout_hashes = set(pd.util.hash_pandas_object(holdout, index=False))
    assert not development_hashes & holdout_hashes


def test_fault_injection_failed_serialization_stops_before_holdout(tmp_path):
    path = tmp_path / "fault.csv"
    dataset(path, ProblemType.MULTICLASS)
    request = Request(dataset=path, problem_type=ProblemType.MULTICLASS, target="target")
    with patch("backend.app.ml_engine.engine.joblib.dump", side_effect=OSError("controlled write failure")):
        with pytest.raises(EngineError, match="serialization"):
            run(request, tmp_path)
    import json
    report = next(tmp_path.rglob("pipeline_validation.json"))
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["decision"] == "rejected"
    assert data["holdout_consumed"] is False
    assert not list(tmp_path.rglob("best_model.joblib"))


def test_fault_injection_poor_minority_recall_blocks_publication(tmp_path):
    path = tmp_path / "fault.csv"
    frame = dataset(path, ProblemType.BINARY)
    frame = frame.drop(frame[frame["target"] == "class-0"].index[18:])
    rng = np.random.default_rng(123)
    for column in frame.columns.difference(["target"]):
        frame[column] = rng.normal(size=len(frame))
    frame.to_csv(path, index=False)
    request = Request(dataset=path, problem_type=ProblemType.BINARY, target="target",
                      acceptance=[MetricConstraint(metric="minority_recall", operator="min", value=1)])
    with pytest.raises(EngineError, match="required acceptance check"):
        run(request, tmp_path)
    assert not list(tmp_path.rglob("best_model.joblib"))



def test_fault_injection_incorrect_preprocessing_fit_partition(tmp_path, monkeypatch):
    """Inject validation rows into training indices before fold-local preprocessing can fit."""
    from backend.app.ml_engine import training

    path = tmp_path / "fault.csv"
    dataset(path, ProblemType.MULTICLASS)
    request = Request(dataset=path, problem_type=ProblemType.MULTICLASS, target="target")
    original = training.StratifiedKFold.split

    def overlap(self, frame, target, groups):
        for train, validation in original(self, frame, target, groups):
            yield np.append(train, validation[0]), validation

    monkeypatch.setattr(training.StratifiedKFold, "split", overlap)
    with pytest.raises(EngineError, match="overlapping input groups"):
        run(request, tmp_path)
    assert not list(tmp_path.rglob("best_model.joblib"))



def test_fault_injection_severe_overfitting_rejects_memorizing_estimator(tmp_path):
    """Train a tree on features unrelated to binary labels and check its development gate."""
    import json

    rng = np.random.default_rng(712)
    path = tmp_path / "noise.csv"
    frame = pd.DataFrame(rng.normal(size=(360, 8)))
    frame["target"] = np.where(np.arange(len(frame)) < 36, "rare", "common")
    frame.to_csv(path, index=False)
    request = Request(dataset=path, problem_type=ProblemType.BINARY, target="target",
                      models=["decision_tree_classifier"])
    with pytest.raises(EngineError, match="No candidate"):
        run(request, tmp_path)
    candidate, = json.loads(next(tmp_path.rglob("model_comparison.json")).read_text(encoding="utf-8"))
    assert any(check["id"] == "severe_overfitting" and check["status"] == "FAIL" for check in candidate["checks"])

def test_fault_injection_imputer_failure_is_diagnosed(tmp_path, monkeypatch):
    """Force a missing-value transform failure and verify worker evidence drives its diagnosis."""
    import json
    from backend.app.ml_engine.preprocessing import PrepareColumns
    from backend.app.orchestrator.correction import diagnose_worker

    path = tmp_path / "fault.csv"
    frame = dataset(path, ProblemType.MULTICLASS)
    frame.loc[::13, frame.columns[0]] = np.nan
    frame.to_csv(path, index=False)
    request = Request(dataset=path, problem_type=ProblemType.MULTICLASS, target="target")

    def imputer_failure(self, data):
        raise EngineError("Controlled imputer failure left missing values in transformed input.")

    monkeypatch.setattr(PrepareColumns, "transform", imputer_failure)
    with pytest.raises(EngineError, match="No candidate") as error:
        run(request, tmp_path)
    evidence = next(tmp_path.rglob("model_comparison.json"))
    issue = diagnose_worker(evidence.parent, str(error.value))
    assert issue["code"] == "missing_values"
    assert all(row["status"] == "failed" for row in json.loads(evidence.read_text(encoding="utf-8")))
    assert not list(tmp_path.rglob("best_model.joblib"))
