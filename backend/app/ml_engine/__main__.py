"""Expose standalone CSV inspection and bounded CPU training through a Python CLI."""
import argparse
import json
from pathlib import Path
from time import sleep

from pydantic import BaseModel, ValidationError

from .config import EngineError, Request
from .engine import inspect
from .jobs import RunManager, run_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "profile", "recommend", "train"])
    parser.add_argument("request", type=Path, help="Path to a JSON engine request")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    options = parser.parse_args()
    try:
        request = Request.model_validate_json(options.request.read_text(encoding="utf-8-sig"))
        if options.action != "train":
            result = inspect(request, options.action, options.workspace)
            print(result.model_dump_json(indent=2) if isinstance(result, BaseModel) else json.dumps(result, indent=2))
            return int(isinstance(result, BaseModel) and not result.valid)
        manager = RunManager(options.workspace)
        try:
            state = manager.start(request)
            while state.status == "running":
                sleep(0.15)
                state = manager.status(state.run_id)
            print(state.model_dump_json())
            directory = run_directory(manager.workspace, state.run_id)
            if state.status == "complete":
                print((directory / "results.json").read_text(encoding="utf-8"))
                return 0
            return 1
        except KeyboardInterrupt:
            return 130
        finally:
            manager.close()
    except (EngineError, OSError, ValidationError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
