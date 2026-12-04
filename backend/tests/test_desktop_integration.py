"""Verify the desktop contracts, persistent draft idempotency and replay cursor."""
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.test_workflows import wait


def test_desktop_readiness_and_durable_project(tmp_path):
    settings = Settings(workspace=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        readiness = client.get("/api/health/readiness")
        assert readiness.status_code == 200
        assert readiness.json()["desktop_api"] == 1
        assert all(readiness.json()["checks"].values())
        assert client.get("/api/health/readiness", headers={"Origin": "https://example.org"}).status_code == 403
        project = client.post("/api/workflows/projects").json()
        payload = {"prompt": "Classify the Iris dataset", "project_id": project["project_id"], "use_llm": False}
        start = client.post("/api/workflows/start", json=payload)
        assert start.status_code == 202
        run = start.json()["run_id"]
        assert client.post("/api/workflows/start", json=payload).json()["run_id"] == run
        wait(client, run, "waiting_for_user")
        first = client.get(f"/api/inspection/runs/{run}/replay?after=0&limit=2").json()["frames"]
        assert [frame["sequence_number"] for frame in first] == [1, 2]
        assert all(frame["run_id"] == run for frame in first)

    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        pending = client.get(f"/api/workflows/{run}/interactions").json()["pending"]
        other = client.post("/api/workflows/start", json={"prompt": "A separate project", "use_llm": False}).json()
        assert other["project_id"] != project["project_id"]
        wait(client, other["run_id"], "waiting_for_user")
        answer = {"approved": True, "problem_type": "multiclass_classification"}
        assert client.post(f"/api/workflows/{other['run_id']}/interactions/{pending['id']}/respond", json=answer).status_code == 409
        assert client.post(f"/api/workflows/{run}/interactions/{pending['id']}/respond", json=answer).status_code == 202
        wait(client, run, "waiting_for_user")
        assert client.get(f"/api/workflows/{run}/dataset").json() is None
        with client.websocket_connect(f"ws://127.0.0.1/ws?inspection_run_id={run}&after=2") as socket:
            assert socket.receive_json()["type"] == "connection_status"
            event = socket.receive_json()
            assert (event["run_id"], event["sequence_number"]) == (run, 3)
