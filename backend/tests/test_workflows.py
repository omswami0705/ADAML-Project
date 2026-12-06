"""Exercise real LangGraph checkpoints, user decisions and the local CPU training workflow."""
from time import monotonic, sleep

from fastapi.testclient import TestClient
from sklearn.datasets import load_iris

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.agents.workflow_agents import Agents
from backend.app.ml_engine.config import EngineError


def wait(client, run, expected):
    deadline = monotonic() + 45
    while monotonic() < deadline:
        status = client.get(f"/api/workflows/{run}").json()
        if status["status"] != "running":
            assert status["status"] == expected, status
            return
        sleep(0.08)
    raise AssertionError("Workflow did not finish within the test budget.")


def respond(client, run, kind, **options):
    body = client.get(f"/api/workflows/{run}/interactions").json()["pending"]
    assert body["kind"] == kind
    response = client.post(f"/api/workflows/{run}/interactions/{body['id']}/respond", json={"approved": True, **options})
    assert response.status_code == 202, response.text


def test_upload_restart_resume_and_training(tmp_path):
    settings = Settings(workspace=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        iris = load_iris(as_frame=True).frame.to_csv(index=False)
        dataset = client.post("/api/datasets/upload?filename=iris.csv", content=iris, headers={"Content-Type": "text/csv"})
        assert dataset.status_code == 201, dataset.text
        record = dataset.json()
        start = client.post("/api/workflows/start", json={"prompt": "classify Iris", "use_llm": False, "dataset_id": record["id"]})
        assert start.status_code == 202, start.text
        run = start.json()["run_id"]
        wait(client, run, "waiting_for_user")

    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        respond(client, run, "requirements", problem_type="multiclass_classification", target="target")
        wait(client, run, "waiting_for_user")
        respond(client, run, "preprocessing")
        wait(client, run, "waiting_for_user")
        respond(client, run, "training")
        wait(client, run, "completed")
        state = client.get(f"/api/workflows/{run}/state").json()
        assert len(state["agents"]) == 8
        assert state["data"]["evaluation"]["metrics"]["accuracy"] > 0.8
        assert state["data"]["development"]["validation"]["validation_status"] == "passed"
        assert "flowchart" in client.get(f"/api/workflows/{run}/graph").json()["mermaid"]
        with client.websocket_connect(f"ws://127.0.0.1/ws?workflow_run_id={run}") as socket:
            types = []
            while True:
                item = socket.receive_json()
                types.append(item["type"])
                if item["type"] == "workflow.status":
                    break
        assert "workflow.agent.finished" in types and "workflow.interaction.answered" in types
        trace = client.get(f"/api/inspection/runs/{run}/snapshot").json()
        assert trace["overview"]["status"] == "completed"
        assert any(row["payload"]["field"] == "training_id" for row in trace["communications"])
        assert trace["state_history"] and trace["tools"] and trace["training"]["evaluation_report.json"]
        assert trace["artifacts"] and any(item["consumers"] for item in trace["artifacts"])
        archive = client.post(f"/api/workflows/{run}/exports", json={})
        assert archive.status_code == 201, archive.text
        manifest = archive.json()
        assert manifest["algorithm"] == state["data"]["selected_model"]["algorithm"]
        assert not manifest["options"]["include_dataset"]
        assert all(item["path"] != "data/raw/dataset.csv" for item in manifest["files"])
        assert client.get(f"/api/workflows/{run}/exports/{manifest['export_id']}/download").content.startswith(b"PK")
        frames = client.get(f"/api/inspection/runs/{run}/replay?after=4&limit=3").json()
        assert [row["sequence_number"] for row in frames["frames"]] == [5, 6, 7]
        with client.websocket_connect(f"ws://127.0.0.1/ws?inspection_run_id={run}&after=4") as socket:
            assert socket.receive_json()["type"] == "connection_status"
            assert socket.receive_json()["sequence_number"] == 5
        assert client.get(f"/api/inspection/runs/{run}/artifacts/00000000-0000-0000-0000-000000000000").status_code == 404


def test_unsupported_and_user_cancellation(tmp_path):
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        unsupported = client.post("/api/workflows/start", json={"prompt": "Use reinforcement learning", "use_llm": False}).json()["run_id"]
        wait(client, unsupported, "failed")
        paused = client.post("/api/workflows/start", json={"prompt": "An unspecified workflow", "use_llm": False}).json()["run_id"]
        wait(client, paused, "waiting_for_user")
        assert client.post(f"/api/workflows/{paused}/cancel").json()["status"] == "cancelled"
        assert client.post(f"/api/workflows/{paused}/resume").status_code == 409


def test_synthetic_regression_and_clustering_with_retry(tmp_path, monkeypatch):
    original = Agents.training
    failed = set()

    async def fail_once(self, state):
        if state.answer and state.input.problem_type == "clustering" and state.run_id not in failed:
            failed.add(state.run_id)
            raise EngineError("Injected recoverable training failure.")
        return await original(self, state)

    monkeypatch.setattr(Agents, "training", fail_once)
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        for task, metric in (("regression", "rmse"), ("clustering", "silhouette")):
            run = client.post("/api/workflows/start", json={"prompt": f"Run {task}", "problem_type": task,
                                                           "use_llm": False}).json()["run_id"]
            wait(client, run, "waiting_for_user")
            respond(client, run, "dataset", synthetic=True)
            wait(client, run, "waiting_for_user")
            respond(client, run, "preprocessing")
            wait(client, run, "waiting_for_user")
            respond(client, run, "training")
            if task == "clustering":
                wait(client, run, "failed")
                assert client.post(f"/api/workflows/{run}/retry").status_code == 202
            wait(client, run, "completed")
            state = client.get(f"/api/workflows/{run}/state").json()
            assert state["data"]["evaluation"]["metrics"][metric] is not None


def test_provider_download_failure_retains_dataset_choices():
    import asyncio
    from types import SimpleNamespace
    from uuid import uuid4

    from backend.app.dataset_engine.providers import ProviderError
    from backend.app.orchestrator.state import Answer, Input, Run

    async def unavailable(*args, **kwargs):
        raise ProviderError("Provider download unavailable.")

    candidate = uuid4()
    services = SimpleNamespace(ml=SimpleNamespace(workspace=None), datasets=SimpleNamespace(
        select=lambda *args, **kwargs: None, download=unavailable,
    ))
    state = Run(
        project_id=uuid4(), run_id=uuid4(), input=Input(prompt="Find churn data"),
        answer=Answer(approved=True, candidate_id=candidate),
        data={"requirements": {"problem_type": "binary_classification"},
              "dataset_candidates": [{"id": str(candidate), "metadata": {"name": "churn"}}]},
    )
    result = asyncio.run(Agents(SimpleNamespace(state=services)).dataset(state))
    assert result.interaction.kind == "acquisition"
    assert result.interaction.options[0]["candidate_id"] == str(candidate)


def test_guided_iris_suggests_target_and_trains_after_one_approval(tmp_path):
    assert Agents.suggested_target("predict churn", ["Age", "Churn"], None) == "Churn"
    assert Agents.suggested_target("predict a result", ["target", "label"], None) is None
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        iris = load_iris(as_frame=True).frame.to_csv(index=False)
        dataset = client.post("/api/datasets/upload?filename=iris.csv", content=iris, headers={"Content-Type": "text/csv"}).json()
        run = client.post("/api/workflows/start", json={
            "prompt": "Classify Iris species", "use_llm": False, "guided": True, "dataset_id": dataset["id"],
        }).json()["run_id"]
        wait(client, run, "waiting_for_user")
        respond(client, run, "requirements", problem_type="multiclass_classification")
        wait(client, run, "waiting_for_user")
        assert client.get(f"/api/workflows/{run}/state").json()["data"]["dataset"]["target"] == "target"
        respond(client, run, "preprocessing")
        wait(client, run, "completed")
