"""Index existing ADAML JSONL traces in local SQLite with stable event IDs and replay cursors."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, JsonValue

from ..llm.service import sanitize
from ..ml_engine.jobs import run_directory


class Event(BaseModel):
    event_id: UUID
    run_id: UUID
    execution_id: UUID | None
    parent_event_id: UUID | None
    agent_id: str
    event_type: str
    timestamp: datetime
    sequence_number: int
    status: str | None
    message: str
    payload: dict[str, JsonValue]


def public(value):
    """Remove hidden reasoning and common sensitive fields from inspection records."""
    if isinstance(value, dict):
        return {key: public(item) for key, item in sanitize(value).items()
                if key.casefold() not in {"thinking", "chain_of_thought", "private_reasoning", "raw_rows", "preview"}}
    if isinstance(value, list):
        return [public(item) for item in value]
    return sanitize(value)


class Store:
    def __init__(self, workspace):
        self.workspace = workspace.resolve()
        directory = self.workspace / "observability"
        if directory.resolve() != directory:
            raise ValueError("Unsafe observability directory.")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "events.sqlite3"
        if self.path.resolve() != self.path:
            raise ValueError("Unsafe event database.")
        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS cursor (run TEXT PRIMARY KEY, offset INTEGER NOT NULL, seq INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS event (run TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL,
                    agent TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY (run, seq));
                CREATE TABLE IF NOT EXISTS parent (run TEXT NOT NULL, execution TEXT NOT NULL, event_id TEXT NOT NULL,
                    PRIMARY KEY (run, execution));
                CREATE INDEX IF NOT EXISTS event_kind ON event(run, kind, seq);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def sync(self, run_id):
        folder = run_directory(self.workspace, UUID(str(run_id)))
        path = folder / "events.jsonl"
        if not path.is_file() or path.resolve() != path:
            return
        run = str(run_id)
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            offset, seq = connection.execute("SELECT offset,seq FROM cursor WHERE run=?", (run,)).fetchone() or (0, 0)
            if path.stat().st_size < offset:
                raise ValueError("The indexed event log was truncated.")
            with path.open("rb") as stream:
                stream.seek(offset)
                while (line := stream.readline()).endswith(b"\n"):
                    row = json.loads(line)
                    seq += 1
                    event = self.normalize(connection, run, seq, row)
                    connection.execute("INSERT INTO event VALUES (?,?,?,?,?)",
                                       (run, seq, event.event_type, event.agent_id, event.model_dump_json()))
                    offset = stream.tell()
            connection.execute("INSERT OR REPLACE INTO cursor VALUES (?,?,?)", (run, offset, seq))

    @staticmethod
    def normalize(connection, run, seq, row):
        details = public(row.get("tool_result") or {})
        if not isinstance(details, dict):
            details = {"result": details}
        kind = row["operation"]
        identifier = uuid5(NAMESPACE_URL, f"adaml:{run}:{seq}")
        execution = details.get("execution_id") or details.get("invocation_id")
        parent = None
        if execution:
            entry = connection.execute("SELECT event_id FROM parent WHERE run=? AND execution=?", (run, execution)).fetchone()
            if entry:
                parent = entry[0]
            else:
                connection.execute("INSERT INTO parent VALUES (?,?,?)", (run, execution, str(identifier)))
        return Event(event_id=identifier, run_id=run, execution_id=execution, parent_event_id=parent,
            agent_id=str(details.get("agent_id") or row["agent"]), event_type=kind,
            sequence_number=seq, timestamp=row["timestamp"],
            status=next((value for value in (details.get("status"), details.get("outcome")) if isinstance(value, str)), None),
            message=str(details.get("message") or details.get("activity") or kind), payload={
                **details, "source": row.get("input_source"), "destination": row.get("output_destination"),
                "duration_ms": row.get("duration_ms"), "error": public(row.get("error") or details.get("error")),
            })

    def events(self, run_id, after=0, limit=100, kind=None, agent=None):
        self.sync(run_id)
        sql = "SELECT body FROM event WHERE run=? AND seq>?"
        parameters = [str(run_id), after]
        if kind is not None:
            sql += " AND kind=?"
            parameters.append(kind)
        if agent is not None:
            sql += " AND agent=?"
            parameters.append(agent)
        with closing(self.connect()) as connection:
            return [json.loads(item[0]) for item in connection.execute(sql + " ORDER BY seq LIMIT ?", (*parameters, limit))]

    def count(self, run_id):
        with closing(self.connect()) as connection:
            return connection.execute("SELECT count(*) FROM event WHERE run=?", (str(run_id),)).fetchone()[0]
