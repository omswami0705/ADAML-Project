"""Exercise real LangGraph checkpoints, user decisions and the local CPU training workflow."""
from time import monotonic, sleep

import pytest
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

def test_fault_injection_ordinal_configuration_runs_graph_correction(tmp_path):
    """An invalid numeric ordinal mapping fails the real worker and is removed by Data Engineering."""
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        iris = load_iris(as_frame=True).frame
        record = client.post("/api/datasets/upload?filename=iris.csv", content=iris.to_csv(index=False),
                             headers={"Content-Type": "text/csv"}).json()
        run = client.post("/api/workflows/start", json={
            "prompt": "Classify Iris species", "problem_type": "multiclass_classification",
            "use_llm": False, "target": "target", "dataset_id": record["id"],
        }).json()["run_id"]
        wait(client, run, "waiting_for_user")
        respond(client, run, "preprocessing", preprocessing={"ordinal_categories": {iris.columns[0]: ["low", "high"]}})
        wait(client, run, "waiting_for_user")
        respond(client, run, "training")
        wait(client, run, "completed")
        data = client.get(f"/api/workflows/{run}/state").json()["data"]
        correction, = data["correction_history"]
        assert correction["issue"]["code"] == "encoding"
        assert correction["responsible_agent"] == "data_engineering"
        assert correction["status"] == "resolved"
        assert correction["before"]["preprocessing"]["ordinal_categories"]
        assert "preprocessing" in correction["invalidated_artifacts"]
        assert data["preprocessing"]["ordinal_categories"] == {}
        assert correction["issue"]["training_id"] != data["training_id"]
        assert [item["agent"] for item in correction["executions"]] == correction["planned_stages"]
        assert data["evaluation"]["metrics"]["accuracy"] > 0.8
        assert (tmp_path / "runs" / correction["issue"]["training_id"] / "model_comparison.json").is_file()


@pytest.mark.parametrize(("fault", "owner", "expected"), [
    ("estimator", "model_selection", "completed"),
    ("invalid_parameters", "training", "completed"),
    ("resource_limit", "resource_analysis", "completed"),
    ("preview", "development", "completed"),
    ("missing_import", "development", "completed"),
    ("prediction_schema", "development", "completed"),
    ("evaluation_report", "evaluation", "completed"),
    ("repeated_estimator", "model_selection", "failed"),
    ("correction_budget", "model_selection", "failed"),
])
def test_fault_injection_routing(tmp_path, monkeypatch, fault, owner, expected):
    """Cause worker or preview failures at service boundaries and observe actual graph execution."""
    from backend.app.llm import code_validation
    from backend.app.ml_engine.jobs import RunManager

    start_job = RunManager.start
    validate_code = code_validation.validate_code
    evaluate = Agents.evaluation
    schema = Agents.prediction_schema
    attempts = []
    previews = []

    def faulty_request(self, request, *args, **kwargs):
        attempts.append(request)
        if fault == "correction_budget":
            if len(attempts) == 1:
                request = request.model_copy(update={"models": ["invalid_for_task"]})
            elif len(attempts) == 2:
                request = request.model_copy(update={"parameters": {request.models[0]: {"invalid_parameter": 1}}})
            else:
                request = request.model_copy(update={"limits": request.limits.model_copy(update={"timeout_seconds": .01})})
        elif len(attempts) == 1 or fault == "repeated_estimator":
            if fault in {"estimator", "repeated_estimator"}:
                request = request.model_copy(update={"models": ["invalid_for_task"]})
            elif fault == "invalid_parameters":
                request = request.model_copy(update={"parameters": {request.models[0]: {"invalid_parameter": 1}}})
            elif fault == "resource_limit":
                request = request.model_copy(update={"limits": request.limits.model_copy(update={"timeout_seconds": .01})})
        return start_job(self, request, *args, **kwargs)

    def faulty_preview(code, filename):
        previews.append(filename)
        if len(previews) == 1:
            if fault == "preview":
                code = "def broken("
            elif fault == "missing_import":
                from unittest.mock import patch

                with patch("backend.app.llm.code_validation.importlib.util.find_spec", return_value=None):
                    return validate_code(code + "\nimport pandas\n", filename)
        return validate_code(code, filename)

    def faulty_schema(self, state, folder):
        features = schema(self, state, folder)
        if fault == "prediction_schema":
            features.pop(next(iter(features)))
        return features

    async def faulty_evaluation(self, state):
        if fault == "evaluation_report" and not state.data.get("correction_history"):
            path = self.workspace / "runs" / state.data["training_id"] / "evaluation_report.json"
            path.write_text('{"split":"incorrect"}', encoding="utf-8")
        return await evaluate(self, state)

    monkeypatch.setattr(Agents, "evaluation", faulty_evaluation)
    monkeypatch.setattr(Agents, "prediction_schema", faulty_schema)
    monkeypatch.setattr(RunManager, "start", faulty_request)
    monkeypatch.setattr(code_validation, "validate_code", faulty_preview)
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        record = client.post("/api/datasets/upload?filename=iris.csv",
                             content=load_iris(as_frame=True).frame.to_csv(index=False),
                             headers={"Content-Type": "text/csv"}).json()
        run = client.post("/api/workflows/start", json={
            "prompt": "Classify Iris species", "problem_type": "multiclass_classification",
            "use_llm": False, "target": "target", "dataset_id": record["id"],
        }).json()["run_id"]
        wait(client, run, "waiting_for_user")
        respond(client, run, "preprocessing")
        wait(client, run, "waiting_for_user")
        respond(client, run, "training")
        wait(client, run, expected)
        data = client.get(f"/api/workflows/{run}/state").json()["data"]
        corrections = data["correction_history"]
        correction = corrections[0]
        assert correction["responsible_agent"] == owner
        assert correction["executions"][0]["agent"] == owner
        assert len(attempts) == {"preview": 1, "missing_import": 1, "prediction_schema": 1, "evaluation_report": 1, "correction_budget": 3}.get(fault, 2)
        if fault == "correction_budget":
            assert [row["status"] for row in corrections] == ["superseded", "failed"]
            assert [row["responsible_agent"] for row in corrections] == ["model_selection", "training"]
            assert data["training_issue"]["code"] == "resources"
        else:
            assert len(corrections) == 1
        if expected == "failed":
            assert data["correction_terminal"]
            assert corrections[-1]["status"] == "failed"
            assert client.post(f"/api/workflows/{run}/retry").status_code == 409
        else:
            assert correction["status"] == "resolved"
            assert data["evaluation"]["metrics"]["accuracy"] > .8
        if fault in {"preview", "missing_import", "prediction_schema"}:
            assert len(previews) == (1 if fault == "prediction_schema" else 2)
            assert correction["issue"]["code"] == {
                "missing_import": "dependencies", "preview": "generated_code", "prediction_schema": "prediction_schema",
            }[fault]
            archive = client.post(f"/api/workflows/{run}/exports", json={})
            assert archive.status_code == 201, archive.text
            assert archive.json()["standalone_verification"]["prediction"] == "passed"
        if fault == "evaluation_report":
            assert correction["issue"]["code"] == "evaluation"
            assert data["evaluation"]["split"] == "holdout"
            assert not any(row["agent"] == "training" for row in correction["executions"])
        if fault == "resource_limit":
            assert data["resources"]["threads"] == 1
            assert not any(row["agent"] == "dataset" for row in correction["executions"])


def test_transductive_export_recomputes_independent_metrics(tmp_path, monkeypatch):
    """Verify exported holdout replication for an estimator with no predict method."""
    from backend.app.agents.workflow_agents import AgentResult
    from backend.app.ml_engine.engine import inspect

    async def choose_transductive(self, state):
        request = self.ml_request(state).model_copy(update={"models": ["agglomerative"]})
        models = inspect(request, "recommend", self.workspace)
        return AgentResult(updates={"models": models})

    monkeypatch.setattr(Agents, "model_selection", choose_transductive)
    with TestClient(create_app(Settings(workspace=tmp_path)), base_url="http://127.0.0.1") as client:
        run = client.post("/api/workflows/start", json={
            "prompt": "Cluster the demo data", "problem_type": "clustering", "use_llm": False,
        }).json()["run_id"]
        wait(client, run, "waiting_for_user")
        respond(client, run, "dataset", synthetic=True)
        wait(client, run, "waiting_for_user")
        respond(client, run, "preprocessing")
        wait(client, run, "waiting_for_user")
        respond(client, run, "training")
        wait(client, run, "completed")
        archive = client.post(f"/api/workflows/{run}/exports", json={})
        assert archive.status_code == 201, archive.text
        result = archive.json()
        assert result["standalone_verification"]["prediction"] == "not_applicable"
        assert result["standalone_verification"]["recomputed_evaluation"] == "passed"


@pytest.mark.parametrize("resume", [True, False])
def test_correction_can_resume_after_restart_or_cancel(tmp_path, monkeypatch, resume):
    """Stop a real checkpointed repair between routing and its first downstream fit."""
    import asyncio
    from threading import Event
    from backend.app.orchestrator.correction import active

    correcting = Event()
    original = Agents.data_engineering

    async def pause_correction(self, state):
        if active(state) and not correcting.is_set():
            correcting.set()
            await asyncio.Event().wait()
        return await original(self, state)

    monkeypatch.setattr(Agents, "data_engineering", pause_correction)
    settings = Settings(workspace=tmp_path)
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        iris = load_iris(as_frame=True).frame
        dataset = client.post("/api/datasets/upload?filename=iris.csv", content=iris.to_csv(index=False),
                              headers={"Content-Type": "text/csv"}).json()
        run = client.post("/api/workflows/start", json={
            "prompt": "Classify Iris", "target": "target", "dataset_id": dataset["id"],
            "problem_type": "multiclass_classification", "use_llm": False,
        }).json()["run_id"]
        wait(client, run, "waiting_for_user")
        respond(client, run, "preprocessing", preprocessing={"ordinal_categories": {iris.columns[0]: ["bad"]}})
        wait(client, run, "waiting_for_user")
        respond(client, run, "training")
        assert correcting.wait(timeout=45)
        before = client.get(f"/api/workflows/{run}/state").json()["data"]["correction_history"]
        snapshot = client.get(f"/api/inspection/runs/{run}/snapshot").json()
        route = next(row for row in snapshot["timeline"] if row["event_type"] == "workflow.correction.routed")
        cursor = route["sequence_number"]
        for after in (cursor - 1, cursor):
            with client.websocket_connect(f"ws://127.0.0.1/ws?inspection_run_id={run}&after={after}") as socket:
                assert socket.receive_json()["type"] == "connection_status"
                assert socket.receive_json()["sequence_number"] == after + 1
        if not resume:
            assert client.post(f"/api/workflows/{run}/cancel").json()["status"] == "cancelled"
            assert client.post(f"/api/workflows/{run}/resume").status_code == 409
            return

    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        assert client.get(f"/api/workflows/{run}").json()["status"] == "paused"
        assert client.post(f"/api/workflows/{run}/resume").status_code == 202
        wait(client, run, "completed")
        data = client.get(f"/api/workflows/{run}/state").json()["data"]
        corrected, = data["correction_history"]
        assert corrected["detector_execution_id"] == before[0]["detector_execution_id"]
        assert [item["agent"] for item in corrected["executions"]].count("training") == 1
        assert corrected["status"] == "resolved"
