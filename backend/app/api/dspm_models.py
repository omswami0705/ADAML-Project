"""Expose typed local DSPM training, evaluation, ranking and explanation endpoints."""
from pathlib import Path
from time import monotonic
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, StrictFloat

from ..dataset_engine.schemas import Metadata, Requirements
from ..dspm.model_data import DataError, load
from ..dspm.model_explain import compare, explain, frame_for, sensitivity
from ..dspm.provenance import provenance
from ..dspm.model_ranking import RankingRequest, rank
from ..dspm.model_registry import activate, directory, load_model, metadata, model_directory, versions
from ..dspm.model_training import TrainingOptions
from ..dspm.workflow import read_json
from ..schemas.project import ProblemType

router = APIRouter(prefix="/api/dspm")


class PredictionInput(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=200)
    features: dict[str, StrictFloat | None]
    problem_type: ProblemType | None = None
    requirements: Requirements | None = None
    metadata: Metadata | None = None
    model_id: UUID | None = None
    allow_experimental: bool = False


class ComparisonInput(BaseModel):
    left: PredictionInput
    right: PredictionInput


class SensitivityInput(PredictionInput):
    feature: str
    alternatives: list[StrictFloat] = Field(min_length=1, max_length=30)


def error(status, message):
    return HTTPException(status, detail={"code": "dspm_error", "message": message})


def artifact(path: Path):
    if path.resolve() != path or not path.is_file():
        raise error(404, "Requested local artifact is unavailable.")
    return read_json(path)


def root(request):
    return request.app.state.dspm_root


def selected(request, model_id):
    base = root(request)
    if model_id is None:
        model_id = artifact(directory(base, "models") / "active.json")["model_id"]
    return model_directory(base, model_id)


@router.get("/training/readiness")
def readiness(request: Request):
    try:
        return load(root(request))[1]
    except (DataError, OSError, ValueError) as failure:
        raise error(422, str(failure)) from None


@router.post("/train", status_code=202)
async def train(payload: TrainingOptions, request: Request):
    if request.app.state.llm.gate.locked():
        raise error(409, "Wait for local Ollama inference before starting training.")
    try:
        return request.app.state.dspm_jobs.start(payload)
    except DataError as failure:
        raise error(409, str(failure)) from None


@router.get("/training/{run_id}/status")
def training_status(run_id: UUID, request: Request):
    result = request.app.state.dspm_jobs.status(run_id)
    if not result:
        raise error(404, "Training run was not found.")
    return result


@router.post("/training/{run_id}/cancel", status_code=202)
def cancel(run_id: UUID, request: Request):
    try:
        return request.app.state.dspm_jobs.cancel(run_id)
    except DataError as failure:
        raise error(409, str(failure)) from None


@router.get("/models")
def models(request: Request):
    return versions(root(request))


@router.get("/training/provenance")
def training_provenance(request: Request, model_id: UUID | None = None):
    try:
        return provenance(root(request), model_id)
    except (DataError, OSError, ValueError) as failure:
        raise error(422, str(failure)) from None


@router.get("/models/active")
def active(request: Request):
    return artifact(selected(request, None) / "model_metadata.json")


@router.get("/models/{model_id}/metadata")
def model_metadata(model_id: UUID, request: Request):
    try:
        return metadata(root(request), model_id)
    except DataError as failure:
        raise error(404, str(failure)) from None


@router.post("/models/{model_id}/activate")
def activate_model(model_id: UUID, request: Request):
    try:
        activate(root(request), model_id)
    except DataError as failure:
        raise error(409, str(failure)) from None
    return {"active": model_id}


@router.get("/evaluation")
def evaluation(request: Request, model_id: UUID | None = None):
    return artifact(selected(request, model_id) / "evaluation.json")


@router.get("/evaluation/comparison")
def evaluation_comparison(request: Request, model_id: UUID | None = None):
    return artifact(selected(request, model_id) / "model_comparison.json")


@router.get("/evaluation/ranking")
def evaluation_ranking(request: Request, model_id: UUID | None = None):
    return artifact(selected(request, model_id) / "ranking_metrics.json")


@router.get("/explain/global")
def global_explanation(request: Request, model_id: UUID | None = None):
    return artifact(selected(request, model_id) / "global_importance.json")


def model_and_task(payload, request):
    if payload.allow_experimental and not payload.model_id:
        raise error(422, "Experimental inference requires an explicit model ID.")
    try:
        pipeline, record = load_model(root(request), payload.model_id, payload.allow_experimental)
    except DataError as failure:
        raise error(409, str(failure)) from None
    task = payload.problem_type or (payload.requirements.problem_type if payload.requirements else None)
    return pipeline, record, task


@router.post("/predict")
def predict(payload: PredictionInput, request: Request):
    started = monotonic()
    try:
        pipeline, record, task = model_and_task(payload, request)
        raw = float(pipeline.predict(frame_for(payload.features, task))[0])
        return {"dataset_id": payload.dataset_id, "raw_prediction": raw,
                "displayed_suitability_score": min(100, max(0, raw)),
                "clipping_adjustment": min(100, max(0, raw)) - raw,
                "model_name": record["algorithm"], "model_version": record["model_id"],
                "feature_schema_version": record["feature_schema_version"], "readiness": record["readiness"],
                "prediction_duration_seconds": monotonic() - started, "explanation_available": True}
    except ValueError as failure:
        raise error(422, str(failure)) from None


@router.post("/explain/prediction")
def prediction_explanation(payload: PredictionInput, request: Request):
    try:
        pipeline, record, task = model_and_task(payload, request)
        result = explain(pipeline, record, payload.features, payload.dataset_id, task)
        return {**result, "requirements": payload.requirements, "metadata": payload.metadata}
    except ValueError as failure:
        raise error(422, str(failure)) from None


@router.post("/explain/comparison")
def comparison(payload: ComparisonInput, request: Request):
    try:
        return compare(prediction_explanation(payload.left, request), prediction_explanation(payload.right, request))
    except ValueError as failure:
        raise error(422, str(failure)) from None


@router.post("/explain/sensitivity")
def sensitivity_analysis(payload: SensitivityInput, request: Request):
    try:
        pipeline, _, task = model_and_task(payload, request)
        return sensitivity(pipeline, payload.features, payload.feature, payload.alternatives, task)
    except ValueError as failure:
        raise error(422, str(failure)) from None


@router.post("/rank")
async def rank_datasets(payload: RankingRequest, request: Request):
    if payload.allow_experimental and not payload.model_id:
        raise error(422, "Experimental inference requires an explicit model ID.")
    try:
        return await rank(root(request), payload)
    except (DataError, ValueError) as failure:
        raise error(422, str(failure)) from None


@router.get("/visualizations/models/{model_id}")
def model_visualizations(model_id: UUID, request: Request):
    return artifact(directory(directory(root(request), "model_charts"), str(model_id)) / "visualizations.json")


@router.get("/inspector", response_class=HTMLResponse)
def inspector(request: Request):
    path = directory(root(request), "reports") / "DSPM_Model_Training_and_Explainability_Report.html"
    if path.resolve() != path or not path.is_file():
        raise error(404, "Generate the local model report before opening the inspector.")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@router.get("/traces/{run_id}")
def traces(run_id: UUID, request: Request):
    for category in ("training_runs", "prediction_runs"):
        path = directory(directory(root(request), category), str(run_id)) / "tool_calls.json"
        if path.is_file():
            return artifact(path)
    raise error(404, "DSPM trace was not found.")
