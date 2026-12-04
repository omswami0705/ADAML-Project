"""Verify durable observation IDs, private-field redaction and replay without side effects."""
from uuid import uuid4

from backend.app.agents.base import AgentName
from backend.app.observability.inspection import registry, replay
from backend.app.observability.store import Store
from backend.app.tracing.writer import TraceEvent, TraceWriter


def test_event_replay_restart_and_redaction(tmp_path):
    run, other, execution = uuid4(), uuid4(), uuid4()
    writer = TraceWriter(tmp_path, run)
    for operation in ("workflow.agent.started", "workflow.tool.completed"):
        writer.record(TraceEvent(agent=AgentName.DATASET, operation=operation, tool_result={
            "execution_id": str(execution), "message": "password=not-for-the-trace",
            "thinking": "internal notes", "preview": [{"number": "private example"}]}))
    TraceWriter(tmp_path, other).record(TraceEvent(agent=AgentName.TRAINING, operation="other"))
    store = Store(tmp_path)
    rows = store.events(run)
    assert len(rows) == 2 and rows[1]["parent_event_id"] == rows[0]["event_id"]
    assert rows[0]["sequence_number"] == 1 and rows[1]["sequence_number"] == 2
    assert "not-for-the-trace" not in str(rows) and "internal notes" not in str(rows) and "private example" not in str(rows)
    assert Store(tmp_path).events(run, after=1) == rows[1:]
    assert store.count(run) == 2 and store.events(other)[0]["sequence_number"] == 1
    assert replay(rows, 1)["frames"] == rows[1:]
    assert replay(rows)["mode"] == "observation_only"


def test_index_waits_for_a_complete_jsonl_record(tmp_path):
    run = uuid4()
    writer = TraceWriter(tmp_path, run)
    event = TraceEvent(agent=AgentName.DATASET, operation="workflow.agent.started")
    file = writer.directory / "events.jsonl"
    file.write_text(event.model_dump_json(), encoding="utf-8")
    store = Store(tmp_path)
    assert store.events(run) == []
    with file.open("a", encoding="utf-8") as stream:
        stream.write("\n")
    assert len(store.events(run)) == 1
    assert len(store.events(run)) == 1


def test_registry_rejects_unmanaged_artifact_references(tmp_path):
    run = uuid4()
    writer = TraceWriter(tmp_path, run)
    writer.record(TraceEvent(agent=AgentName.DATASET, operation="workflow.artifact.registered",
                             tool_result={"artifact": "../private/output.json", "fields": ["x"]}))
    assert registry(tmp_path, run, Store(tmp_path).events(run)) == []
