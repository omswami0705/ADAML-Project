"""Verify DSPM collection, embeddings, feature evidence, review, splits, charts and inspection."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.dataset_engine.discovery import FEATURES
from backend.app.dataset_engine.schemas import Metadata
from backend.app.dspm.annotations import import_reviews, read_annotations, summarize, write_csv
from backend.app.dspm.collection import collect, pair_records, problems, record
from backend.app.dspm.embeddings import Embeddings, cosine, embedding_text
from backend.app.dspm.features import baseline, calculate, validate_vector
from backend.app.dspm.preparation import separated
from backend.app.dspm.schemas import Annotation, MODEL
from backend.app.dspm.visualization import chart_specs, render
from backend.app.dspm.workflow import Workflow, jsonl
from backend.app.main import create_app


class MockOllama:
    """Deterministic test double; production preparation uses the real local SDK."""
    def __init__(self):
        self.calls = 0

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=MODEL, digest="fixture-digest")])

    def embed(self, model, *, input, **options):
        assert model == MODEL and options["truncate"] is False
        self.calls += 1
        return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in input])


def test_problem_generation_and_pair_diversity():
    items = problems()
    assert len(items) == 100 and len({item.problem_family_id for item in items}) == 20
    assert len({item.requirements.problem_statement for item in items}) == 100
    catalog = [record(Metadata(dataset_id=str(index), provider="openml", name=name), "2026-01-01")
        for index, name in enumerate(["billing churn", "billing churn", "trade", "telecommunications", "farm"])]
    pairs = pair_records(items[:1], catalog)
    assert len(pairs) == 4 and len({pair.pair_id for pair in pairs}) == 4
    assert [item.pair_id for item in pairs] == [item.pair_id for item in pair_records(items[:1], catalog)]


def test_metadata_collection_cache_and_optional_provider(tmp_path, monkeypatch):
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    calls = []

    def respond(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"data": {"dataset": [{
            "did": 61, "file_id": 61, "name": "iris", "format": "ARFF",
            "quality": [{"name": "NumberOfInstances", "value": "150"}],
        }]}})

    async def execute():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            first, report = await collect(tmp_path, 1, 0, client=http)
            second, _ = await collect(tmp_path, 1, 0, client=http)
        assert first == second and len(calls) == 1
        assert report["count_by_provider"] == {"openml": 1}
        assert "missing" in report["providers"]["kaggle"]
        assert first[0].evidence["row_count"]["source_field"] == "NumberOfInstances"
        assert first[0].evidence["file_size_bytes"]["status"] == "unavailable"

    asyncio.run(execute())


def test_embedding_cache_and_explanations(tmp_path):
    sdk = MockOllama()
    service = Embeddings(tmp_path, sdk)
    problem = problems()[0]
    data = record(Metadata(dataset_id="1", provider="openml", name="Telecom churn",
        target_column=problem.target_description, feature_names=["tenure", "monthly charges"],
        row_count=100, column_count=4, file_size_bytes=1024**2, missing_value_percentage=12), "2026-01-01")
    inputs = [embedding_text(problem=problem), embedding_text(metadata=data.metadata)]
    vectors = service.encode(inputs)
    assert service.encode(inputs) == vectors and sdk.calls == 1
    assert cosine([1, 0], [0, 1]) == 0
    assert cosine([1, 0], [-2, 0]) == -1
    with pytest.raises(ValueError):
        cosine([0, 0], [1, 0])
    values, evidence, _ = calculate(problem, data, vectors, technical=True)
    assert values["semantic_similarity"] == 1 and values["target_match"] == 1
    assert values["feature_overlap"] == 3 / 7 and values["dataset_size_mb"] == 1
    assert values["missing_value_ratio"] == 0.12 and values["duplicate_ratio"] is None
    assert all(item["value"] == values[item["name"]] for item in evidence)
    assert evidence[7]["provenance"]["missing_value_percentage"]["source"] == "openml"
    assert len(evidence[0]["inputs"]["embeddings"][0]["vector_preview"]) == 2
    assert calculate(problems()[-1], data, {})[1][2]["availability"] == "not_applicable"
    decision = baseline(values)
    assert 0 <= decision["score"] <= 100
    assert decision["score"] == pytest.approx(sum(item["points"] for item in decision["contributions"]))
    with pytest.raises(ValueError):
        validate_vector({**values, "feature_overlap": 1.5})


def test_annotations_and_conflict(tmp_path):
    pair = "PAIR_0000000000000001"
    csv = tmp_path / "reviews.csv"
    fields = tuple(Annotation.model_fields)
    content = {"pair_id": pair, "suitability_score": 85, "explanation": "Useful target with adequate coverage.",
               "reviewer_id": "reviewer-a", "review_status": "reviewed"}
    write_csv(csv, [content], fields)
    assert import_reviews(tmp_path, csv, {pair}) == 1
    with pytest.raises(ValueError, match="already annotated"):
        import_reviews(tmp_path, csv, {pair})
    write_csv(csv, [{**content, "review_status": "", "suitability_score": 120}], fields)
    with pytest.raises(ValueError):
        read_annotations(csv, {pair})
    first = Annotation.model_validate(content)
    second = first.model_copy(update={"reviewer_id": "reviewer-b", "suitability_score": 50})
    scores, report = summarize([first, second])
    assert scores == {} and report["conflicts"] == [pair]
    assert report["reviewer_mean_absolute_difference"] == 35


def test_grouped_splits_and_weak_exclusion():
    rows = [{"pair_id": f"{index}:{sample}", "problem_family_id": f"family-{index}",
             "label_source": "human", "review_status": "reviewed", "problem_type": "regression",
             "duplicate_group": f"catalog-{index}-{sample}"} for index in range(10) for sample in range(3)]
    rows.append({**rows[0], "pair_id": "weak", "label_source": "weak", "review_status": "weak"})
    splits, manifest, disjoint = separated(rows)
    assert manifest["status"] == "complete" and manifest["excluded_non_human"] == 1
    assert len({row["pair_id"] for group in splits.values() for row in group}) == 30
    assert not ({row["problem_family_id"] for row in splits["train"]} & {row["problem_family_id"] for row in splits["test"]})
    assert disjoint["dataset_disjoint_test"]
    assert separated([rows[-1]])[1]["status"] == "incomplete"


def test_workflow_outputs_chart_accuracy_api_and_trace(tmp_path):
    workflow = Workflow(tmp_path, {"seed": 42, "technical": False, "per_problem": 1})
    workflow.run(("problems",))
    meta = Metadata(dataset_id="61", provider="openml", name="Iris", row_count=150,
                    column_count=5, file_format="arff", source_url="https://www.openml.org/d/61")
    item = record(meta, "2026-01-01")
    jsonl(workflow.root / "raw/dataset_metadata.jsonl", [item.model_dump(mode="json")])
    workflow.run(("pairs",))
    workflow.vectors = {}
    (workflow.root / "raw/embedding_report.json").write_text('{}', encoding="utf-8")
    status = workflow.run(("features", "annotations", "build"))
    assert status["status"] == "complete"
    version = json.loads((workflow.root / "processed/dataset_version.json").read_text())
    assert version["sha256"]["processed/dspm_master_dataset.csv"]
    assert not (workflow.root / "processed/dspm_test.csv").exists()
    specs = chart_specs(problems(), [item], [], [], {})
    assert sum(specs["problem_type_distribution"]["series"][0]["y"]) == 100
    result = render(workflow.root, {key: specs[key] for key in ("problem_type_distribution", "suitability_distribution")}, version["version"])
    assert result["suitability_distribution"]["status"] == "unavailable"
    chart = json.loads((workflow.root / result["problem_type_distribution"]["json"]).read_text())
    assert sum(chart["observations"]["series"][0]["y"]) == 100
    assert (workflow.root / result["problem_type_distribution"]["png"]).read_bytes().startswith(b"\x89PNG")
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        page = client.get("/api/dspm/pairs?offset=1&limit=2").json()
        assert len(page["records"]) == 2 and page["offset"] == 1
        pair = page["records"][0]["pair_id"]
        assert client.get(f"/api/dspm/pairs/{pair}/features").json()["names"] == list(FEATURES)
        assert len(client.get(f"/api/dspm/pairs/{pair}/explanation").json()["calculations"]) == 15
        assert client.get("/api/dspm/dataset/statistics").json()["pairs"] == 100
        assert client.get("/api/dspm/dataset/preview", headers={"Origin": "https://outside.example"}).status_code == 403
        assert client.get("/api/dspm/pairs/not-a-pair/features").status_code == 422
    events = (tmp_path / "runs" / str(workflow.run_id) / "events.jsonl").read_text()
    assert "dspm.build" in events and "dspm.features" in events
