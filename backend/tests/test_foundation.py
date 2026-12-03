"""Exercise the FastAPI endpoints and trace persistence with pytest."""
import json

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import pytest

from backend.app.agents.base import AgentName
from backend.app.main import app
from backend.app.schemas.project import ProjectState, Requirements
from backend.app.tracing.writer import Artifact, TraceEvent, TraceWriter


def test_health_and_websocket():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"service": "adaml", "status": "ok"}
        with client.websocket_connect("/ws", headers={"origin": "file://"}) as socket:
            assert socket.receive_json() == {"type": "connection_status", "status": "connected"}


def test_websocket_rejects_web_origin():
    with TestClient(app) as client, pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://example.com"}):
            pass


def test_trace_writes_snapshots_and_ordered_events(tmp_path):
    requirements = Requirements(prompt="Predict house prices")
    state = ProjectState(requirements=requirements)
    writer = TraceWriter(tmp_path, state.run_id)
    agent = AgentName.REQUIREMENTS
    writer.artifact(agent, Artifact.INPUT, requirements)
    writer.shared_state(state)
    writer.record(TraceEvent(agent=agent, operation="started", input_source="user"))
    writer.record(TraceEvent(agent=agent, operation="finished", duration_ms=35))
    folder = tmp_path / "runs" / str(state.run_id)
    assert json.loads((folder / "requirements" / "input.json").read_text()) == requirements.model_dump()
    assert ProjectState.model_validate_json((folder / "shared_state.json").read_text()) == state
    lines = (folder / "events.jsonl").read_text().splitlines()
    assert [TraceEvent.model_validate_json(line).operation for line in lines] == ["started", "finished"]
