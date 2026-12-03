"""Write observable agent events to run JSONL and save typed JSON snapshots."""
import os
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue

from ..agents.base import AgentName


class TraceEvent(BaseModel):
    agent: AgentName
    operation: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    input_source: str | None = None
    output_destination: str | None = None
    tool: str | None = None
    tool_result: JsonValue = None
    decision_summary: str | None = None
    duration_ms: float | None = Field(default=None, ge=0)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class Artifact(StrEnum):
    INPUT = "input.json"
    TOOL_CALLS = "tool_calls.json"
    OUTPUT = "output.json"


class TraceSink(Protocol):
    def record(self, event: TraceEvent) -> None: ...

    def artifact(self, agent: AgentName, kind: Artifact, payload: BaseModel) -> None: ...

    def shared_state(self, state: BaseModel) -> None: ...


class TraceWriter:
    """Persist traces from one backend process."""

    _lock = Lock()

    def __init__(self, workspace: Path, run_id: UUID) -> None:
        self.directory = workspace / "runs" / str(run_id)
        self.directory.mkdir(parents=True, exist_ok=True)

    def record(self, event: TraceEvent) -> None:
        with self._lock, (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(event.model_dump_json() + "\n")

    def artifact(self, agent: AgentName, kind: Artifact, payload: BaseModel) -> None:
        self._snapshot(self.directory / agent.value / kind.value, payload)

    def shared_state(self, state: BaseModel) -> None:
        self._snapshot(self.directory / "shared_state.json", state)

    @staticmethod
    def _snapshot(path: Path, payload: BaseModel) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(payload.model_dump_json(indent=2) + "\n")
                stream.close()
                os.replace(temporary, path)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
