"""Exercise acquisition, provider normalization, dataset safety and the ADAML ML handoff."""
import json
from time import monotonic, sleep
from zipfile import ZipFile

import httpx
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_iris

from backend.app.core.config import Settings
from backend.app.dataset_engine.discovery import assess, equivalence, features, queries
from backend.app.dataset_engine.providers import Kaggle, OpenML, ProviderError
from backend.app.dataset_engine.schemas import Metadata, Requirements
from backend.app.dataset_engine.storage import Cache, DatasetError, materialize
from backend.app.main import create_app
from backend.app.ml_engine.config import Limits

IRIS = load_iris(as_frame=True).frame.to_csv(index=False).encode()
LOCAL = "http://127.0.0.1"


def wait(client, path):
    until = monotonic() + 35
    while monotonic() < until:
        body = client.get(path).json()
        if body.get("status") != "running":
            return body
        sleep(0.08)
    pytest.fail(f"Timed out waiting for {path}")


@pytest.fixture
def session(tmp_path):
    app = create_app(Settings(workspace=tmp_path))
    with TestClient(app, base_url=LOCAL) as client:
        yield client, app


def uploads(client, raw=IRIS, filename="iris.csv"):
    return client.post("/api/datasets/upload", params={"filename": filename}, content=raw, headers={"Content-Type": "text/csv"})


def test_upload_validate_preview_duplicate_delete_and_synthetic(session):
    client, app = session
    response = uploads(client)
    assert response.status_code == 201, response.text
    record = response.json()
    identifier = record["id"]
    path = f"/api/datasets/{identifier}"
    assert not record["ready"] and record["confirmation_required"]
    duplicate = uploads(client).json()
    assert duplicate["id"] != identifier and duplicate["duplicate_of"] == identifier
    assert client.get(f"{path}/metadata").json()["row_count"] == 150
    assert len(client.get(f"{path}/preview").json()) == 5
    assert client.get(f"{path}/profile").json()["dtypes"]["target"] == "int64"
    assert client.get(f"{path}/features").json()["values"][0] is None
    assert len(client.get("/api/datasets/local?limit=1").json()) == 1
    body = client.post(f"{path}/validate", json={
        "approved": True, "requirements": {"problem_type": "multiclass_classification", "target": "target"},
    }).json()
    assert body["ready"] and body["validation"]["valid"]
    raw = app.state.datasets.root / identifier / "dataset.csv"
    assert raw.read_bytes() == IRIS
    events = []
    with client.websocket_connect(f"ws://127.0.0.1/ws?dataset_run_id={body['run_id']}") as socket:
        assert socket.receive_json()["type"] == "connection_status"
        while (message := socket.receive_json())["type"] != "dataset.status":
            events.append(message)
    assert any(event["type"] == "dataset.ready" for event in events)
    note = raw.parent / "notes.txt"
    note.write_text("keep", encoding="utf-8")
    assert client.delete(path).status_code == 409 and note.is_file()
    note.unlink()
    assert client.delete(path).status_code == 204
    assert client.get(f"{path}/metadata").status_code == 404
    assert client.post("/api/datasets/synthetic", json={"problem_type": "regression"}).status_code == 409
    first = client.post("/api/datasets/synthetic", json={"problem_type": "regression", "approved": True, "missing_ratio": 0.1}).json()
    second = client.post("/api/datasets/synthetic", json={"problem_type": "regression", "approved": True, "missing_ratio": 0.1}).json()
    assert first["metadata"]["provider"] == "synthetic" and first["metadata"]["missing_value_percentage"] > 0
    assert first["sha256"] == second["sha256"] and not first["ready"]


def test_upload_errors_and_paths(session):
    client, app = session
    assert uploads(client, b"x,y\n1,2,3\n").status_code == 422
    assert uploads(client, filename="foo.json").status_code == 422
    assert client.get("/api/datasets/local", headers={"Host": "outside.example"}).status_code == 403
    assert client.get("/api/datasets/local", headers={"Origin": "null"}).status_code == 403
    assert client.get("/api/datasets/%2e%2e/metadata").status_code in {404, 422}
    assert not app.state.datasets.root.joinpath("foo.json").exists()
    app.state.datasets.byte_limit = 10
    assert uploads(client).status_code == 413


def test_queries_compatibility_features_and_duplicates():
    requirements = Requirements(problem_statement="Predict iris species", domain="flowers", target="class",
                                expected_features=["petal_length"], problem_type="multiclass_classification")
    assert queries(requirements)[:3] == ["flowers class", "iris species", "flowers"]
    metadata = OpenML.normalize({"did": 61, "name": "iris", "format": "ARFF", "file_id": 61,
                                "quality": [{"name": "NumberOfClasses", "value": "3"}]})
    assert metadata.class_count == 3
    assert equivalence(metadata, metadata.model_copy())
    assert not equivalence(metadata, Metadata(provider="kaggle", dataset_id="other/iris", name="iris"))
    vector = features(metadata, requirements, Limits())
    assert vector.names[0] == "semantic_similarity"
    assert vector.missing[0] and vector.values[0] is None and vector.values[1] == 1
    assert vector.values[5] is None
    assert assess(metadata, requirements, Limits()).status == "potentially_compatible"
    assert assess(metadata.model_copy(update={"file_format": "jpg"}), requirements, Limits()).status == "incompatible"
    assert Kaggle.normalize({"ref": "author/iris", "title": "Iris", "totalBytes": 55, "licenseName": "CC0"}).file_size_bytes == 55


def test_cache_ttl(tmp_path):
    cache = Cache(tmp_path / "store.sqlite3", 0)
    cache.put("search", "key", {"valid": True})
    assert cache.get("search", "key") == {"valid": True}
    assert cache.get("search", "key", fresh=True) is None


@pytest.mark.parametrize("unsafe", ["../escape.csv", "C:/escape.csv", "a\\..\\escape.csv", "CON.csv"])
def test_unsafe_archive(tmp_path, unsafe):
    archive = tmp_path / "package.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(unsafe, IRIS)
    with pytest.raises(DatasetError, match="unsafe"):
        materialize(archive, tmp_path / "result.csv", "zip", None, 100_000)


def test_archive_requires_member_and_bounds(tmp_path):
    archive = tmp_path / "package.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("a.csv", IRIS)
        output.writestr("folder/b.csv", IRIS)
    destination = tmp_path / "result.csv"
    with pytest.raises(DatasetError) as error:
        materialize(archive, destination, "zip", None, 100_000)
    assert error.value.details["files"] == ["a.csv", "folder/b.csv"]
    with pytest.raises(DatasetError, match="expanded byte limit"):
        materialize(archive, destination, "zip", "a.csv", 10)
    materialize(archive, destination, "zip", "folder/b.csv", 100_000)
    assert destination.read_bytes() == IRIS


def test_provider_timeout_and_missing_auth(tmp_path, monkeypatch, session):
    client, app = session
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    alice = app.state.datasets.providers["kaggle"]
    with pytest.raises(ProviderError, match="missing"):
        alice.authentication()

    def timeout(request):
        raise httpx.ReadTimeout("private transport details")

    http = httpx.AsyncClient(transport=httpx.MockTransport(timeout))
    app.state.datasets.providers = {"openml": OpenML(http), "kaggle": Kaggle(http)}
    status = client.get("/api/datasets/providers/status").json()
    assert [item["status"] for item in status] == ["unavailable", "unavailable"]
    assert "timed out" in status[0]["message"] and "private transport" not in str(status)


def test_mocked_search_download_and_train(session, monkeypatch):
    client, app = session
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-for-tests")
    requests = []
    definition = {"did": 61, "name": "iris", "description": "Iris flower measurements",
                  "format": "CSV", "file_id": 61, "default_target_attribute": "target", "licence": "CC0"}

    def provider_response(request):
        requests.append(request.url.path)
        path = request.url.path
        if request.url.host == "www.kaggle.com":
            if path.endswith("/list"):
                return httpx.Response(200, json=[{"ref": "author/iris", "title": "Iris measurements", "totalBytes": 4000}])
            return httpx.Response(200, json={"datasetFiles": [{"name": "iris.csv"}]})
        if path.endswith("/download/61"):
            return httpx.Response(200, content=IRIS)
        if path.endswith("/features/61"):
            return httpx.Response(200, json={"data_features": {"feature": [{"name": "target"}]}})
        if "/data/list/" in path:
            return httpx.Response(200, json={"data": {"dataset": [definition, definition]}})
        return httpx.Response(200, json={"data_set_description": definition})

    http = httpx.AsyncClient(transport=httpx.MockTransport(provider_response))
    engine = app.state.datasets
    engine.providers = {"openml": OpenML(http), "kaggle": Kaggle(http)}
    request = {"problem_statement": "iris flowers", "problem_type": "multiclass_classification", "target": "target"}
    search_id = client.post("/api/datasets/search", json=request).json()["run_id"]
    search = wait(client, f"/api/datasets/search/{search_id}")["result"]
    assert search["method"] == "preliminary_rule_based" and len(search["candidates"]) == 2
    assert all(candidate["features"]["values"][0] is None for candidate in search["candidates"])
    count = len(requests)
    cached_id = client.post("/api/datasets/search", json=request).json()["run_id"]
    assert wait(client, f"/api/datasets/search/{cached_id}")["result"]["cached"]
    assert len(requests) == count
    candidate = next(item["id"] for item in search["candidates"] if item["metadata"]["provider"] == "openml")
    prefix = f"/api/datasets/{candidate}"
    assert client.post(f"{prefix}/select", json={"search_id": search_id}).status_code == 409
    assert client.post(f"{prefix}/select", json={"search_id": search_id, "license_reviewed": True}).status_code == 200
    download_id = client.post(f"{prefix}/download", json={"search_id": search_id}).json()["run_id"]
    download = wait(client, f"/api/datasets/runs/{download_id}")
    assert download["status"] == "complete", download
    acquired = download["result"]
    identifier = acquired["id"]
    assert acquired["metadata"]["metadata_provenance"]["row_count"] == "local_profile"
    new_download = client.post(f"{prefix}/download", json={"search_id": search_id}).json()["run_id"]
    assert wait(client, f"/api/datasets/runs/{new_download}")["result"]["cached"]
    assert requests.count("/data/v1/download/61") == 1
    ready = client.post(f"/api/datasets/{identifier}/validate", json={
        "approved": True, "requirements": {"problem_type": "multiclass_classification", "target": "target"},
    }).json()
    train_id = client.post("/api/ml/train", json={
        "dataset": ready["relative_path"], "target": "target", "problem_type": "multiclass_classification",
        "models": ["logistic_regression"],
    }).json()["run_id"]
    state = wait(client, f"/api/ml/runs/{train_id}")
    assert state["status"] == "complete", state
    result = client.get(f"/api/ml/runs/{train_id}/results").json()
    assert result["evaluation"]["metrics"]["accuracy"] > 0.9
    traces = engine.workspace / "runs"
    events = [json.loads(line) for line in (traces / download_id / "events.jsonl").read_text().splitlines()]
    assert any(event["operation"] == "dataset.download.progress" for event in events)
    assert (traces / search_id / "dataset/candidate_features.json").is_file()
    assert (traces / train_id / "events.jsonl").is_file()

def test_telecom_departure_search_uses_dataset_catalog_term():
    from backend.app.dataset_engine.discovery import queries
    from backend.app.dataset_engine.schemas import Requirements

    request = Requirements(problem_type="binary_classification", problem_statement=(
        "I want to build a machine learning model that predicts whether a customer will leave a telecom company."
    ))
    assert queries(request)[:2] == ["telco-customer-churn", "churn"]


def test_search_includes_catalog_names_for_common_goals():
    for prompt, task, expected in (
        ("I want to predict house prices", "regression", "house_prices"),
        ("Group customers using clustering", "clustering", "mall_customers"),
        ("Classify Iris species", "multiclass_classification", "iris"),
        ("Predict a penguin species from measurements", "multiclass_classification", "penguin"),
    ):
        request = Requirements(problem_statement=prompt, problem_type=task)
        assert expected in queries(request)


def test_ride_fare_search_requires_topic_and_fare_evidence():
    from backend.app.dataset_engine.discovery import relevance_matches

    request = Requirements(
        problem_statement="Develop a machine learning regression model to accurately predict Rapido ride fares "
                          "based on trip distance, duration, time of day, traffic conditions, weather, demand surge, "
                          "and vehicle category",
        problem_type="regression",
    )
    assert queries(request)[:3] == ["rapido ride fares", "ride fare prediction", "taxi fare"]
    for name in ("AI Developer Productivity Dataset", "Homicide Reports", "Human Development Report 2015",
                 "Global Country Development & Prosperity Index", "Stack Overflow Developer Survey", "City Taxi Locations"):
        item = Metadata(provider="kaggle", dataset_id="example/data", name=name)
        assert not relevance_matches(item, request)
    assert relevance_matches(Metadata(provider="kaggle", dataset_id="example/taxi-fare", name="Taxi fare prediction"), request)


@pytest.mark.parametrize(("prompt", "task", "relevant", "unrelated"), [
    ("Predict hotel cancellations using weather and dates", "binary_classification",
     "Hotel cancellation bookings", "Historical weather and dates"),
    ("Classify bird species based on body mass", "multiclass_classification",
     "Bird species measurements", "Human body mass survey"),
    ("Predict house prices using floor area", "regression",
     "House sale price records", "Commercial floor area inventory"),
    ("Cluster retail shoppers using transaction frequency", "clustering",
     "Retail shopper purchases", "Network transaction frequency"),
])
def test_relevance_uses_prediction_goal_before_input_features(prompt, task, relevant, unrelated):
    from backend.app.dataset_engine.discovery import relevance_matches

    request = Requirements(problem_statement=prompt, problem_type=task)
    assert relevance_matches(Metadata(provider="kaggle", dataset_id="owner/first", name=relevant), request)
    assert not relevance_matches(Metadata(provider="kaggle", dataset_id="owner/second", name=unrelated), request)


def test_openml_exact_miss_uses_canonical_paginated_catalog(tmp_path):
    import asyncio
    from backend.app.dataset_engine.providers import SearchBudget
    from backend.app.dataset_engine.storage import Cache

    urls = []

    def response(request):
        urls.append(request.url)
        if "data_name" in request.url.path:
            return httpx.Response(412, json={"error": {"code": 372}})
        if "/offset/0/" in request.url.path:
            entry = {"did": 42, "name": "employee-turnover", "format": "CSV"}
        else:
            entry = {"did": 43, "name": "employee-attrition", "format": "ARFF"}
        return httpx.Response(200, json={"data": {"dataset": [entry]}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            provider = OpenML(client, SearchBudget(pages=2, retries=0))
            provider.cache = Cache(tmp_path / "catalog.sqlite", 3600)
            result = await provider.search(["employee attrition"], 4)
            assert {entry.dataset_id for entry in result} == {"42", "43"}
            assert provider.cache.get("openml_catalog_cursor", "active") == {"offset": 2}

    asyncio.run(run())
    assert all(url.host == "www.openml.org" for url in urls)
    assert any("/offset/1/" in url.path for url in urls)


def test_kaggle_public_pagination_and_rate_limit(tmp_path, monkeypatch):
    import asyncio
    from backend.app.dataset_engine.providers import ProviderError, SearchBudget

    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    pages = []

    def response(request):
        assert "authorization" not in request.headers
        page = int(request.url.params["page"])
        pages.append(page)
        if page == 1 and len(pages) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=[
            {"ref": f"owner/iris-{page}-{i}", "titleNullable": f"Iris {i}"} for i in range(20 if page == 1 else 1)
        ])

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            provider = Kaggle(client, SearchBudget(pages=2, retries=1))
            results = await provider.search(["iris"], 21)
            assert len(results) == 21
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(401))) as client:
            with pytest.raises(ProviderError) as error:
                await Kaggle(client).search(["iris"], 5)
            assert error.value.code == "credentials_missing"
            monkeypatch.setenv("KAGGLE_API_TOKEN", "test-invalid")
            with pytest.raises(ProviderError) as error:
                await Kaggle(client).search(["iris"], 5)
            assert error.value.code == "invalid_credentials"

    asyncio.run(run())
    assert pages == [1, 1, 2]


def test_search_expands_employee_departure_and_excludes_approval_from_fraud():
    from backend.app.dataset_engine.discovery import queries, relevance_matches

    request = Requirements(problem_statement="Predict whether an employee will leave a company", problem_type="binary_classification")
    assert "employee attrition" in queries(request)
    fraud = Requirements(problem_statement="Credit card fraud detection", problem_type="binary_classification")
    approval = Metadata(dataset_id="owner/approval", provider="kaggle", name="Credit Card Approval",
                        description="Credit card approval decisions. Might be useful for fraud research.")
    assert not relevance_matches(approval, fraud)
