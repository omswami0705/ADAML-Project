"""Run bounded CPU training outside FastAPI's event loop with cooperative cancellation."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock
from uuid import uuid4

from ..ml_engine.engine import write_json
from .model_data import DataError
from .model_registry import directory
from .model_training import run
from .workflow import read_json


class Cancelled(Exception):
    """Stop a DSPM worker at the next training checkpoint."""


class ModelJobs:
    def __init__(self, root):
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dspm-cpu")
        self.lock = RLock()
        self.active = None

    def folder(self, run_id, create=False):
        return directory(directory(self.root, "training_runs", create), str(run_id), create)

    def update(self, run_id, status, **details):
        state = {"run_id": str(run_id), "status": status, **details}
        write_json(self.folder(run_id, True) / "status.json", state)
        return state

    def start(self, options):
        with self.lock:
            if self.active is not None:
                raise DataError("A DSPM training worker is already active.")
            run_id, signal = uuid4(), Event()
            state = self.update(run_id, "running")
            self.active = (run_id, signal)
            self.pool.submit(self.work, run_id, options, signal)
            return state

    def work(self, run_id, options, signal):
        def checkpoint():
            if signal.is_set():
                raise Cancelled
        try:
            model = run(self.root, options, run_id, checkpoint)
            final = {"status": "complete", "model_id": model["model_id"]}
        except Cancelled:
            final = {"status": "cancelled"}
        except DataError as error:
            final = {"status": "blocked", "error": str(error)}
        except Exception as error:
            final = {"status": "failed", "error": f"Training failed ({type(error).__name__})."}
        with self.lock:
            try:
                self.update(run_id, **final)
            finally:
                self.active = None

    def status(self, run_id):
        with self.lock:
            path = self.folder(run_id) / "status.json"
            if path.is_file() and path.resolve() == path:
                result = read_json(path)
                if result["status"] in {"running", "cancelling"} and (not self.active or self.active[0] != run_id):
                    return {**result, "status": "failed", "error": "Backend restarted before training finished."}
                return result
            output = self.folder(run_id) / "output.json"
            if output.is_file() and output.resolve() == output:
                return {"run_id": str(run_id), "status": "complete", "model_id": read_json(output)["model_id"]}
            return None

    def cancel(self, run_id):
        with self.lock:
            if self.active is None or self.active[0] != run_id:
                raise DataError("No active training job matches this run.")
            self.active[1].set()
            return self.update(run_id, "cancelling")

    async def close(self):
        with self.lock:
            if self.active is not None:
                self.active[1].set()
        await asyncio.to_thread(self.pool.shutdown, wait=True)
