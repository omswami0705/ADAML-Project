"""Validate local ML API requests, confine CSV paths and manage asynchronous training runs."""
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request as HttpRequest
from pydantic import BaseModel

from ..ml_engine.config import EngineError, Request, Validation
from ..ml_engine.engine import inspect
from ..ml_engine.jobs import Busy, JobState, run_directory

router = APIRouter(prefix="/api/ml")


class Recommendation(BaseModel):
    name: str
    reason: str
    estimated_cost: str
    scaling: str
    sparse_compatible: bool
    supports_prediction: bool
    max_rows: int | None
    primary_metric: str
    parameters: dict[str, Any]


class Result(BaseModel):
    run_id: UUID
    selected_model: str
    evaluation: dict[str, Any]
    reports: dict[str, Any]
    artifacts: list[str]


def api_error(status, code, message):
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def local_csv(workspace: Path, path: Path) -> Path:
    root = workspace.resolve()
    datasets = root / "datasets"
    if path.anchor or ".." in path.parts or not path.parts or path.parts[0] != "datasets":
        raise api_error(422, "invalid_path", "Use a workspace-relative path under datasets/.")
    try:
        candidate = (root / path).resolve(strict=True)
    except FileNotFoundError as error:
        raise api_error(404, "dataset_not_found", "CSV was not found.") from error
    except (OSError, ValueError, RuntimeError) as error:
        raise api_error(422, "invalid_path", "CSV path could not be resolved.") from error
    if datasets.resolve() != datasets or not candidate.is_relative_to(datasets):
        raise api_error(422, "invalid_path", "CSV path must remain inside the workspace dataset directory.")
    if candidate.suffix.lower() != ".csv" or not candidate.is_file():
        raise api_error(422, "invalid_dataset", "Provide a CSV file.")
    return candidate


def resolved(payload, request):
    return payload.model_copy(update={"dataset": local_csv(request.app.state.ml.workspace, payload.dataset)})


def inspect_dataset(payload, request, action):
    try:
        return inspect(resolved(payload, request), action, request.app.state.ml.workspace)
    except EngineError as error:
        raise api_error(422, "dataset_error", str(error)) from error
    except OSError as error:
        raise api_error(422, "dataset_unreadable", "The dataset could not be read.") from error


@router.post("/validate", response_model=Validation)
def validate_dataset(payload: Request, request: HttpRequest):
    return inspect_dataset(payload, request, "validate")


@router.post("/profile", response_model=dict[str, Any])
def profile_dataset(payload: Request, request: HttpRequest):
    return inspect_dataset(payload, request, "profile")


@router.post("/recommend-models", response_model=list[Recommendation])
def recommend_models(payload: Request, request: HttpRequest):
    return inspect_dataset(payload, request, "recommend")


@router.post("/train", status_code=202, response_model=JobState)
async def train(payload: Request, request: HttpRequest):
    if request.app.state.llm.gate.locked():
        raise api_error(409, "llm_busy", "Wait for local Ollama inference before starting training.")
    try:
        return request.app.state.ml.start(resolved(payload, request))
    except Busy as error:
        raise api_error(409, "worker_busy", str(error)) from error
    except EngineError as error:
        raise api_error(422, "training_error", str(error)) from error


@router.get("/runs/{run_id}", response_model=JobState)
def status(run_id: UUID, request: HttpRequest):
    try:
        return request.app.state.ml.status(run_id)
    except (FileNotFoundError, EngineError) as error:
        raise api_error(404, "run_not_found", "Run was not found.") from error


@router.get("/runs/{run_id}/results", response_model=Result)
def results(run_id: UUID, request: HttpRequest):
    state = status(run_id, request)
    if state.status != "complete":
        raise api_error(409, "results_unavailable", f"Run status is {state.status}.")
    directory = run_directory(request.app.state.ml.workspace, run_id)

    def read(filename):
        return json.loads((directory / filename).read_text(encoding="utf-8"))

    report_names = [
        "evaluation_report", "model_comparison", "model_metadata",
        "model_recommendations", "preprocessing_report", "training_report", "feature_report", "visualizations",
    ]
    return {
        **read("results.json"), "reports": {name: read(f"{name}.json") for name in report_names},
        "artifacts": [f"artifacts/{entry.name}" for entry in sorted((directory / "artifacts").iterdir())],
    }


@router.post("/runs/{run_id}/cancel", status_code=202, response_model=JobState)
def cancel(run_id: UUID, request: HttpRequest):
    status(run_id, request)
    try:
        return request.app.state.ml.cancel(run_id)
    except Busy as error:
        raise api_error(409, "run_not_active", str(error)) from error
