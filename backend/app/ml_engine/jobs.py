"""Supervise a Windows-spawned training worker with cancellation, deadlines and persisted status."""
import json
import multiprocessing
import threading
from pathlib import Path
from typing import Literal
from time import monotonic
from uuid import UUID, uuid4

from pydantic import BaseModel

from ..agents.base import AgentName
from ..tracing.writer import TraceEvent, TraceWriter
from .config import Cancelled, EngineError, Request
from .engine import run, write_json


class JobState(BaseModel):
    run_id: UUID
    status: Literal["running", "cancelling", "complete", "failed", "cancelled", "timed_out"]
    error: str | None = None


class Busy(EngineError):
    """Signal that the local service already owns a running worker."""


def run_directory(workspace: Path, run_id: UUID) -> Path:
    root = workspace.resolve()
    runs = root / "runs"
    directory = runs / str(run_id)
    if runs.is_symlink() or directory.is_symlink() or directory.resolve() != directory:
        raise EngineError("Run folder must be an ordinary workspace directory.")
    return directory


def worker(request_data: dict, workspace: Path, run_id: UUID, stop):
    def checkpoint():
        if stop.is_set():
            raise Cancelled("Training cancelled.")

    directory = run_directory(workspace, run_id)
    try:
        result = run(Request.model_validate(request_data), workspace, run_id, checkpoint)
        checkpoint()
        write_json(directory / "results.json", result)
    except Cancelled:
        return
    except EngineError as error:
        write_json(directory / "failure.json", {"error": str(error)})
    except Exception as error:
        write_json(directory / "failure.json", {"error": f"Unexpected training failure ({type(error).__name__})."})


class RunManager:
    """Own a single bounded worker per ADAML backend process."""

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve()
        self.context = multiprocessing.get_context("spawn")
        self.lock = threading.Lock()
        self.active = None
        self.closed = False

    def start(self, request: Request, run_id: UUID | None = None) -> JobState:
        request = request.model_copy(update={"dataset": request.dataset.resolve()})
        with self.lock:
            if self.closed or self.active is not None:
                raise Busy("A training worker is active or the service is shutting down.")
            run_id = run_id or uuid4()
            directory = run_directory(self.workspace, run_id)
            directory.mkdir(parents=True, exist_ok=False)
            state = self._set(directory, run_id, "running")
            stop = self.context.Event()
            process = self.context.Process(
                target=worker, args=(request.model_dump(mode="json"), self.workspace, run_id, stop),
            )
            try:
                started = monotonic()
                process.start()
            except (OSError, RuntimeError) as error:
                self._set(directory, run_id, "failed", "Unable to start the local worker.")
                raise EngineError("Unable to start the local worker.") from error
            watcher = threading.Thread(
                target=self._watch,
                args=(run_id, directory, process, stop, started + request.limits.timeout_seconds),
                daemon=True,
            )
            self.active = (run_id, stop, watcher)
            watcher.start()
            return state

    def _watch(self, run_id, directory, process, stop, deadline):
        try:
            status, error = "failed", "Training worker exited before producing results."
            while process.is_alive():
                remaining = deadline - monotonic()
                if stop.is_set() or remaining <= 0:
                    if stop.is_set():
                        status, error = "cancelled", "Training cancelled."
                        process.join(min(0.5, max(0, remaining)))
                    else:
                        status, error = "timed_out", "Training exceeded its deadline."
                    if process.is_alive():
                        process.terminate()
                        process.join(1)
                    if process.is_alive():
                        process.kill()
                        process.join()
                    break
                process.join(min(0.1, remaining))
            else:
                if stop.is_set():
                    status, error = "cancelled", "Training cancelled."
                elif process.exitcode == 0 and (directory / "results.json").is_file():
                    status, error = "complete", None
                elif (directory / "failure.json").is_file():
                    error = json.loads((directory / "failure.json").read_text(encoding="utf-8"))["error"]
            with self.lock:
                if stop.is_set() and status != "timed_out":
                    status, error = "cancelled", "Training cancelled."
                if status in {"cancelled", "timed_out"}:
                    TraceWriter(self.workspace, run_id).record(TraceEvent(
                        agent=AgentName.TRAINING, operation=status, input_source="worker_supervisor",
                        output_destination=f"runs/{run_id}", tool="multiprocessing", error=error,
                    ))
                self._set(directory, run_id, status, error)
                self.active = None
        finally:
            process.close()
            with self.lock:
                if self.active is not None and self.active[0] == run_id:
                    self.active = None

    @staticmethod
    def _set(directory, run_id, status, error=None):
        state = JobState(run_id=run_id, status=status, error=error)
        write_json(directory / "status.json", state.model_dump(mode="json"))
        return state

    def status(self, run_id: UUID) -> JobState:
        with self.lock:
            state = JobState.model_validate_json(
                (run_directory(self.workspace, run_id) / "status.json").read_text(encoding="utf-8")
            )
            if state.status in {"running", "cancelling"} and (self.active is None or self.active[0] != run_id):
                directory = run_directory(self.workspace, run_id)
                if (directory / "results.json").is_file():
                    return self._set(directory, run_id, "complete")
                return self._set(directory, run_id, "failed", "Backend restarted before training finished.")
            return state

    def cancel(self, run_id: UUID) -> JobState:
        with self.lock:
            if self.active is None or self.active[0] != run_id:
                raise Busy("This run has no active worker.")
            state = JobState.model_validate_json(
                (run_directory(self.workspace, run_id) / "status.json").read_text(encoding="utf-8")
            )
            if state.status != "running":
                raise Busy("This run has no active worker.")
            self.active[1].set()
            return state.model_copy(update={"status": "cancelling"})

    def close(self):
        with self.lock:
            self.closed = True
            active = self.active
            if active:
                active[1].set()
        if active:
            active[2].join()
