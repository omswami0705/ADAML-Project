"""Verify the ADAML FastAPI routes, WebSocket events and spawned worker lifecycle."""
from time import monotonic, sleep
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.schemas.project import ProblemType
from backend.tests.test_ml_engine import dataset


@pytest.fixture
def client(tmp_path):
    directory = tmp_path / "datasets"
    directory.mkdir()
    dataset(directory / "data.csv", ProblemType.BINARY)
    app = create_app(Settings(workspace=tmp_path))
    with TestClient(app, base_url="http://127.0.0.1") as session:
        yield session


def payload(**settings):
    return {"dataset": "datasets/data.csv", "target": "target", "models": ["logistic_regression"], **settings}


def wait_for_terminal(client, run_id):
    deadline = monotonic() + 30
    while monotonic() < deadline:
        status = client.get(f"/api/ml/runs/{run_id}").json()
        if status["status"] != "running":
            return status
        sleep(0.10)
    pytest.fail("Worker did not return a terminal state")


def test_ml_api_and_progress(client):
    assert client.post("/api/ml/validate", json=payload()).json()["valid"]
    assert client.post("/api/ml/profile", json=payload()).json()["rows"] == 569
    assert client.post("/api/ml/recommend-models", json=payload()).json()[0]["name"] == "logistic_regression"
    response = client.post("/api/ml/train", json=payload())
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    with client.websocket_connect(f"ws://127.0.0.1/ws?run_id={run_id}", headers={"origin": "file://"}) as socket:
        assert socket.receive_json()["type"] == "connection_status"
        events = []
        while True:
            event = socket.receive_json()
            if event["type"] == "ml_status":
                assert event["status"] == "complete", event
                break
            events.append(event)
        assert any(event["operation"] == "candidate_finished" for event in events)
    result = client.get(f"/api/ml/runs/{run_id}/results")
    assert result.status_code == 200
    assert result.json()["evaluation"]["metrics"]["accuracy"] > 0.9


def test_http_errors(client):
    assert client.post("/api/ml/validate", json=payload(), headers={"Origin": "http://127.0.0.1"}).status_code == 200
    assert client.post("/api/ml/profile", json=payload(dataset="../data.csv")).status_code == 422
    assert client.post("/api/ml/profile", json=payload(dataset="datasets/../data.csv")).status_code == 422
    assert client.post("/api/ml/profile", json=payload(dataset="datasets/missing.csv")).status_code == 404
    assert client.post("/api/ml/profile", json=payload(), headers={"Origin": "https://example.com"}).status_code == 403
    assert client.post("/api/ml/profile", json=payload(), headers={"Host": "bad.example"}).status_code == 403
    assert client.get(f"/api/ml/runs/{uuid4()}").status_code == 404


def test_cancel_and_hard_timeout(client):
    response = client.post("/api/ml/train", json=payload())
    run_id = response.json()["run_id"]
    assert client.post("/api/ml/train", json=payload()).status_code == 409
    assert client.post(f"/api/ml/runs/{run_id}/cancel").status_code == 202
    assert wait_for_terminal(client, run_id)["status"] == "cancelled"
    assert client.get(f"/api/ml/runs/{run_id}/results").status_code == 409
    response = client.post("/api/ml/train", json=payload(limits={"timeout_seconds": 0.01}))
    timed_id = response.json()["run_id"]
    assert wait_for_terminal(client, timed_id)["status"] == "timed_out"
