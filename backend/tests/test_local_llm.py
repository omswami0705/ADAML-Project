"""Verify local Ollama routing, output repair, deterministic tools and traced API behavior."""
import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.llm.code_validation import validate_code
from backend.app.llm.report import chart_specs, prune_expired, records
from backend.app.llm.schemas import Generate, Requirements, Task
from backend.app.llm.service import CODER, EMBEDDER, REASONER, LLMError, LocalLLM, local_url, requirement_checks, route
from backend.app.main import create_app


class Stub:
    """Emulate the official SDK without contacting a real model in unit tests."""
    def __init__(self, answers=(), delay=0):
        self.answers = iter(answers)
        self.delay = delay
        self.calls = []

    async def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=name, size=1000) for name in (REASONER, CODER, EMBEDDER)])

    async def ps(self):
        return SimpleNamespace(models=[])

    async def chat(self, model, **kwargs):
        self.calls.append((model, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        if kwargs.get("stream"):
            async def chunks():
                yield SimpleNamespace(message=SimpleNamespace(content="Local ML guidance.", thinking="private hidden text"))
            return chunks()
        raw = next(self.answers)
        return SimpleNamespace(message=SimpleNamespace(content=raw, thinking="private hidden text"),
                               model_dump=lambda: {"eval_count": 25, "prompt_eval_count": 10, "load_duration": 3})


def test_registry_and_requirement_compatibility():
    assert route(Task.CODE)["model"] == CODER
    assert route(Task.DSPM)["model"] == REASONER
    with pytest.raises(ValueError):
        local_url("https://outside.example")
    req = Requirements(project_title="Cost", problem_statement="Predict costs", problem_type="regression",
                       preferred_metrics=["accuracy"])
    result = requirement_checks(req, {"target_type": "categorical", "answers": {"dataset": "yes"}})
    assert not result["ready"] and any("numeric" in issue for issue in result["issues"])
    assert {item["key"] for item in result["questions"]} == {"target", "metric"}


def test_repair_redaction_and_persisted_context(tmp_path):
    output = {"project_title": "Churn", "problem_statement": "Estimate churn", "problem_type": "binary_classification"}
    stub = Stub(["bad JSON", json.dumps(output)])
    layer = LocalLLM(tmp_path, client=stub)
    identifier, project = uuid4(), uuid4()
    result = asyncio.run(layer.request(Task.REQUIREMENTS, Generate(
        prompt="Predict churn password=private-key-value", conversation_id=identifier, project_id=project)))
    assert result["output"]["validation"]["questions"]
    assert len(stub.calls) == 2 and stub.calls[0][1]["think"] is False
    assert stub.calls[0][1]["keep_alive"] == 0 and stub.calls[0][1]["options"]["num_ctx"] == 4096
    assert LocalLLM(tmp_path, client=stub).conversation(identifier)["state"]["requirements"]["project_title"] == "Churn"
    path = tmp_path / "runs" / result["run_id"] / "llm" / result["invocation_id"]
    assert "private-key-value" not in (path / "input.json").read_text()
    assert "private hidden text" not in "".join(file.read_text(encoding="utf-8") for file in path.iterdir())
    stats = records(layer)
    assert stats[0]["outcome"] == "repaired"
    assert chart_specs(stats)["token_usage"]["series"][0]["y"] == [10.0]


def test_invalid_recommendations_and_signed_dspm_evidence(tmp_path):
    invalid = json.dumps({"recommendations": [{"algorithm":"imaginary_model","reason":"Invalid"}]})
    layer = LocalLLM(tmp_path, client=Stub([invalid] * 3))
    with pytest.raises(LLMError, match="did not pass validation"):
        asyncio.run(layer.request(Task.RECOMMEND, Generate(prompt="Suggest", context={"problem_type":"regression"})))
    response = json.dumps({"positive_factors":["target_match"],"negative_factors":["row_count"]})
    layer = LocalLLM(tmp_path, client=Stub([response]))
    evidence = {"score": 52.09033203125, "ranking": ["a","b"], "contributions":{"target_match":1.25,"row_count":-0.75}}
    result = asyncio.run(layer.request(Task.DSPM, Generate(prompt="Explain", context=evidence)))
    assert result["output"]["evidence"] == evidence and "target match raised" in result["output"]["summary"]


def test_static_checks_and_code_header(tmp_path):
    assert validate_code("import subprocess\nsubprocess.run(['x'])", "../x.py")["validation_status"] == "failed"
    assert not validate_code("def broken(:", "valid.py")["syntax_valid"]
    answer = json.dumps({"filename":"train.py","language":"python","purpose":"Fit a model","dependencies":[],
                         "code":"def fit(X, y):\n    return X, y"})
    layer = LocalLLM(tmp_path, client=Stub([answer]))
    result = asyncio.run(layer.request(Task.CODE, Generate(prompt="Create training utility", context={"filename":"train.py"})))
    assert result["output"]["header_added"] and result["output"]["validation"]["validation_status"] == "passed"


def test_timeout_and_generation_resource_guard(tmp_path):
    layer = LocalLLM(tmp_path, timeout=0.08, client=Stub(delay=0.5))
    with pytest.raises(LLMError) as bad:
        asyncio.run(layer.request(Task.REQUIREMENTS, Generate(prompt="A project")))
    assert bad.value.code == "timeout"
    guarded = LocalLLM(tmp_path, client=Stub(), training_busy=lambda: True)
    with pytest.raises(LLMError) as blocked:
        asyncio.run(guarded.request(Task.REQUIREMENTS, Generate(prompt="A project")))
    assert blocked.value.code == "training_active"


def test_retention_only_prunes_known_expired_trace_files(tmp_path):
    layer = LocalLLM(tmp_path, client=Stub())
    invocation = layer.invocation()
    invocation.save("output", {"example": True})
    metadata = layer.cache.get("invocation", invocation.invocation_id)
    layer.cache.put("invocation", invocation.invocation_id, {**metadata, "created_at": 1})
    unrelated = invocation.directory / "manual-note.txt"
    unrelated.write_text("Keep this file.")
    assert prune_expired(layer) == 0 and unrelated.exists()
    unrelated.unlink()
    assert prune_expired(layer) == 1 and not invocation.directory.exists()


def test_job_stream_and_confirmation_api(tmp_path):
    model = json.dumps({"project_title":"Churn","problem_statement":"Predict churn","problem_type":"binary_classification"})
    app = create_app(Settings(workspace=tmp_path))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        app.state.llm.client = Stub([model])
        url = "/api/llm"
        assert client.get(url + "/status").json()["available"]
        job = client.post(url + "/jobs/requirement_analysis", json={"prompt":"Predict churn"}).json()
        identifier = job["invocation_id"]
        with client.websocket_connect(f"ws://127.0.0.1/ws?llm_invocation_id={identifier}") as socket:
            events = []
            while True:
                row = socket.receive_json()
                events.append(row["type"])
                if row["type"] == "llm.request.completed":
                    break
        assert "llm.output.validation.completed" in events
        assert client.get(f"{url}/traces/{identifier}").json()["parsed_output"]["problem_type"] == "binary_classification"
        stream = client.post(url + "/stream", json={"prompt":"Explain CSV"})
        assert "Local ML guidance" in stream.text and "private hidden text" not in stream.text
        assert client.post(url + "/tools/execute", json={"name":"shell"}).status_code == 404
        assert client.post(url + "/tools/execute", json={"name":"profile_dataset","arguments":{}}).status_code == 422
        request = {"name":"synthetic_dataset", "arguments":{"problem_type":"clustering","approved":True}}
        pending = client.post(url + "/tools/execute", json=request).json()["output"]
        assert pending["status"] == "confirmation_required"
        approval = pending["confirmation_id"]
        assert client.post(f"{url}/confirmations/{approval}", json={"state":"approved","response":"Generate synthetic demo data."}).is_success
        confirmed = {**request, "confirmation_id":approval}
        assert client.post(url + "/tools/execute", json=confirmed).is_success
        assert client.post(url + "/tools/execute", json=confirmed).status_code == 409
        app.state.llm.client = Stub(delay=1)
        running = client.post(url + "/jobs/requirement_analysis", json={"prompt":"Predict churn"}).json()["invocation_id"]
        assert client.post(f"{url}/jobs/{running}/cancel").status_code == 202
        assert client.get(f"{url}/jobs/{running}").json()["status"] == "cancelled"
