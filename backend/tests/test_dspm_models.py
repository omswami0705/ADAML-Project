"""Verify DSPM preprocessing, grouped training, trusted artifacts, real SHAP and local APIs."""
import asyncio
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.dataset_engine.discovery import FEATURES
from backend.app.dataset_engine.schemas import Metadata
from backend.app.dspm.annotations import write_csv
from backend.app.dspm.collection import record
from backend.app.dspm.features import baseline
from backend.app.dspm.model_data import COLUMNS, DataError, ModelInputs, load, verify
from backend.app.dspm.model_explain import compare, explain, frame_for, sensitivity, shap_values
from backend.app.dspm.model_metrics import evaluate
from backend.app.dspm.model_ranking import RankingRequest, rank
from backend.app.dspm.model_registry import activate, load_model, model_directory
from backend.app.dspm.model_training import TrainingOptions, run
from backend.app.dspm.preparation import digest
from backend.app.dspm.workflow import jsonl, read_json
from backend.app.main import create_app
from backend.app.ml_engine.engine import write_json


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("dspm-model-workspace")
    root = workspace / "dspm"
    processed = root / "processed"
    processed.mkdir(parents=True)
    (root / "raw").mkdir()
    rows, evidence = [], []
    for family in range(8):
        for item in range(6):
            values = dict.fromkeys(FEATURES, None)
            values.update(semantic_similarity=(item - 3) / 3, row_count=20 + family * 10 + item,
                          column_count=5, target_match=item % 2, feature_overlap=item / 5, problem_type_match=1)
            pair = f"PAIR_{family*10+item:016x}"
            rows.append({"pair_id": pair, "problem_id": f"PROB_{family:03}", "problem_family_id": f"family-{family}",
                         "dataset_id": f"openml:{item}", "problem_type": "binary_classification", "domain": "fixture",
                         **values, **{"missing_" + name: int(value is None) for name, value in values.items()},
                         "suitability_score": None, "label_source": "pending", "review_status": "pending", "split": "unassigned"})
            evidence.append({"pair": {"pair_id": pair}, "baseline": baseline(values)})
    write_csv(processed / "dspm_master_dataset.csv", rows, list(rows[0]))
    write_json(processed / "feature_manifest.json", {"version": "1.0", "model_input_columns": COLUMNS})
    write_json(processed / "split_manifest.json", {"status": "incomplete"})
    write_json(processed / "dataset_quality_report.json", {})
    jsonl(processed / "pair_evidence.jsonl", evidence)
    jsonl(root / "raw/dataset_metadata.jsonl", [{"metadata": {"provider": "openml", "dataset_id": str(item)},
                                               "duplicate_group": f"dataset-{item}"} for item in range(6)])
    write_json(processed / "dataset_version.json", {"version": "fixture", "feature_schema_version": "1.0",
               "sha256": {path.relative_to(root).as_posix(): digest(path)
                          for folder in (processed, root / "raw") for path in folder.iterdir()}})
    return root


@pytest.fixture(scope="module")
def trained(corpus):
    return run(corpus, TrainingOptions(mode="rule-proxy", optimize=True, trials=1, folds=2))


def test_load_readiness_and_family_validation(corpus):
    _, status = load(corpus)
    assert status["status"] == "blocked" and status["label_sources"] == {"pending": 48}
    grouped, report = load(corpus, "rule-proxy")
    assert report["status"] == "experimental" and not report["independent_test"]
    assert not report["leakage_checks"]["family_overlap"]
    collision = {**grouped, "test": grouped["train"].copy()}
    with pytest.raises(DataError, match="crosses"):
        verify(collision)


def test_preprocessing_preserves_zero_and_indicators():
    values = dict.fromkeys(FEATURES, None)
    values.update(row_count=0, semantic_similarity=0.5)
    frame = pd.concat([frame_for(values, "clustering"), frame_for({**values, "row_count": 99})])
    model = ModelInputs().fit(frame)
    result = model.transform(frame)
    assert result[0, FEATURES.index("row_count")] == 0
    assert result[0, len(FEATURES) + FEATURES.index("row_count")] == 0
    assert result[0, len(FEATURES) + FEATURES.index("domain_match")] == 1
    assert result[0, -2] == 1 and result[1, -2] == 0
    with pytest.raises(ValueError):
        frame_for({**values, "semantic_similarity": 2})


def test_known_ranking_metrics():
    frame = pd.DataFrame({"problem_id": ["p"] * 6, "pair_id": list("abcdef"),
                          "suitability_score": [90, 80, 65, 50, 20, 0]})
    measured = evaluate(frame, frame.suitability_score)
    assert measured["mae"] == 0 and measured["ranking"]["ndcg_at_5"] == 1
    assert measured["ranking"]["mrr"] == 1
    assert evaluate(frame, np.zeros(6))["spearman"] is None


def test_rank_fallback_excludes_incompatible_and_unrelated_records(tmp_path, monkeypatch):
    class OfflineEmbeddings:
        def __init__(self, _root):
            pass

        def encode(self, _texts):
            return {}

    monkeypatch.setattr("backend.app.dspm.model_ranking.Embeddings", OfflineEmbeddings)
    root = tmp_path / "dspm"
    (root / "raw").mkdir(parents=True)
    entries = [Metadata(provider="openml", dataset_id=str(i), name=name, file_format=format_name, row_count=rows)
               for i, (name, format_name, rows) in enumerate([
                   ("churn records", "csv", 500), ("churn images", "png", 500), ("churn archive", "csv", 500_000),
                   ("tic tac toe", "csv", 500),
               ])]
    jsonl(root / "raw/dataset_metadata.jsonl", [record(item, "2026-01-01").model_dump(mode="json") for item in entries])
    result = asyncio.run(rank(root, RankingRequest(problem_statement="Predict churn", target="churn", cached_only=True)))
    assert result["method"] == "rule_based_fallback"
    assert [row["dataset_id"] for row in result["ranking"]] == ["openml:0"]
    assert len(result["rejected"]) == 2
    assert result["ranking"][0]["prediction"] is None


def test_agreement_model_versions_both_algorithms_and_shap(corpus, trained):
    version = trained["model_id"]
    path = model_directory(corpus, version)
    assert trained["readiness"] == "experimental"
    assert read_json(path / "evaluation.json")["comparison"]["rule_baseline"]["validation"]["mae"] == 0
    assert len(read_json(path / "optimization_history.json")) == 2
    assert len(read_json(path / "xgboost_learning_history.json")) > 2
    pipeline, info = load_model(corpus, version, True)
    with pytest.raises(DataError):
        load_model(corpus, version)
    with pytest.raises(DataError):
        activate(corpus, version)
    values = dict.fromkeys(FEATURES, None)
    values.update(problem_type_match=1, row_count=20, semantic_similarity=0.2)
    left = explain(pipeline, info, values, "a", "binary_classification")
    right = explain(pipeline, info, {**values, "semantic_similarity": 0.8}, "b", "binary_classification")
    assert left["additivity_error"] < 1e-4 and 0 <= left["displayed_suitability_score"] <= 100
    assert len(left["feature_contributions"]) == len(COLUMNS) + 2
    diff = compare(left, right)
    assert sum(row["contribution_difference"] for row in diff["features"]) == pytest.approx(diff["raw_score_difference"], abs=1e-4)
    assert len(sensitivity(pipeline, values, "feature_overlap", [0, 1])["points"]) == 2
    import joblib
    for name in ("random_forest", "xgboost"):
        fitted = joblib.load(path / f"{name}.joblib")
        _, _, values_shap, _, _ = shap_values(fitted, frame_for(values))
        assert values_shap.shape == (1, len(COLUMNS) + 2)


def test_api_websocket_blocking_and_inspection(corpus, trained):
    with TestClient(create_app(Settings(workspace=corpus.parent)), base_url="http://127.0.0.1") as client:
        assert client.get("/api/dspm/training/readiness").json()["status"] == "blocked"
        assert client.get("/api/dspm/models/active").status_code == 404
        model_id = trained["model_id"]
        assert client.get(f"/api/dspm/evaluation?model_id={model_id}").json()["selected"] in {"random_forest", "xgboost"}
        assert client.get(f"/api/dspm/explain/global?model_id={model_id}").json()["mean_absolute_shap"]
        values = dict.fromkeys(FEATURES, None)
        payload = {"dataset_id": "fixture", "features": values, "model_id": model_id, "allow_experimental": True}
        assert client.post("/api/dspm/predict", json=payload).json()["readiness"] == "experimental"
        assert client.post("/api/dspm/explain/prediction", json=payload).json()["additivity_error"] < 1e-4
        job = client.post("/api/dspm/train", json={}).json()["run_id"]
        events = []
        with client.websocket_connect(f"ws://127.0.0.1/ws?dspm_run_id={job}") as socket:
            while True:
                item = socket.receive_json()
                events.append(item["type"])
                if item["type"] == "dspm.status":
                    assert item["status"] == "blocked"
                    break
        assert "dspm.training.started" in events and "dspm.training.blocked" in events
        assert client.get(f"/api/dspm/traces/{job}").status_code == 200
        assert client.get("/api/dspm/traces/not-a-uuid").status_code == 422

def test_provenance_default_does_not_select_experimental_artifact(tmp_path):
    from backend.app.dspm.provenance import provenance

    result = provenance(tmp_path, None)
    assert result["active_model_id"] is None
    assert "No reviewed model" in result["unavailable"]
