"""Expose ADAML's managed dataset API using typed requests and bounded streaming uploads."""
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ..dataset_engine.schemas import (
    Compatibility, Confirmation, Download, FeatureVector, Metadata, Requirements,
    SearchRequest, Selection, Synthetic,
)
from ..dataset_engine.storage import DatasetError
from ..ml_engine.config import EngineError, Validation
from ..schemas.project import ProblemType

router = APIRouter(prefix="/api/datasets")


class DatasetRecord(BaseModel):
    id: UUID
    run_id: UUID
    metadata: Metadata
    relative_path: str
    sha256: str
    duplicate_of: UUID | None
    ready: bool
    confirmation_required: bool
    clarification_required: bool
    validation: Validation
    possible_targets: list[str]
    features: FeatureVector
    compatibility: Compatibility


class Job(BaseModel):
    run_id: UUID
    status: Literal["running", "complete", "failed", "cancelled"]
    result: dict[str, Any] | None = None
    error: str | None = None
    status_code: int | None = None
    files: list[str] | None = None


@router.post("/upload", status_code=201, response_model=DatasetRecord)
async def upload(request: Request, filename: str = Query(max_length=255),
                 problem_type: ProblemType | None = None, target: str | None = Query(None, max_length=200)):
    engine = request.app.state.datasets
    if request.headers.get("content-type", "").split(";")[0] not in {"text/csv", "application/octet-stream"}:
        raise DatasetError("Send the CSV bytes with Content-Type text/csv.", 415)
    if Path(filename).suffix.lower() != ".csv":
        raise DatasetError("Upload a .csv file.")
    run_id = uuid4()
    total = 0
    with TemporaryFile() as stream:
        async for chunk in request.stream():
            total += len(chunk)
            if total > engine.byte_limit:
                raise DatasetError("Upload exceeds the configured byte limit.", 413)
            await run_in_threadpool(stream.write, chunk)
        stream.seek(0)
        try:
            return await run_in_threadpool(engine.acquire, stream, filename, Requirements(problem_type=problem_type, target=target), run_id)
        except EngineError as error:
            engine.trace(run_id, "error", "CSV could not be loaded.", error=type(error).__name__)
            raise DatasetError("The CSV is malformed or exceeds processing limits.", run_id=str(run_id)) from error


@router.post("/search", status_code=202, response_model=Job)
async def search(payload: SearchRequest, request: Request):
    engine = request.app.state.datasets
    run_id = uuid4()
    return engine.launch(run_id, lambda: engine.search(run_id, payload))


@router.get("/search/{search_id}", response_model=Job)
def search_status(search_id: UUID, request: Request):
    return job_status(search_id, request)


@router.get("/runs/{run_id}", response_model=Job)
def job_status(run_id: UUID, request: Request):
    body = request.app.state.datasets.job(run_id)
    if not body:
        raise DatasetError("Dataset operation was not found.", 404)
    return body


@router.get("/providers/status", response_model=list[dict[str, str]])
async def provider_status(request: Request):
    return await request.app.state.datasets.provider_status()


@router.get("/local", response_model=list[DatasetRecord])
def local(request: Request, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)):
    engine = request.app.state.datasets
    results = []
    for body in engine.cache.list("local", offset, limit):
        try:
            results.append(engine.record(UUID(body["id"])))
        except DatasetError:
            continue
    return results


@router.post("/synthetic", status_code=201, response_model=DatasetRecord)
def synthetic(payload: Synthetic, request: Request):
    return request.app.state.datasets.synthetic(payload, uuid4())


@router.get("/{dataset_id}/metadata", response_model=Metadata)
def metadata(dataset_id: UUID, request: Request):
    return request.app.state.datasets.record(dataset_id)["metadata"]


@router.get("/{dataset_id}/preview", response_model=list[dict[str, Any]])
def preview(dataset_id: UUID, request: Request):
    return request.app.state.datasets.read_report(dataset_id, "profile")["preview"]


@router.get("/{dataset_id}/profile", response_model=dict[str, Any])
def profile(dataset_id: UUID, request: Request):
    return request.app.state.datasets.read_report(dataset_id, "profile")


@router.get("/{dataset_id}/features", response_model=FeatureVector)
def features(dataset_id: UUID, request: Request):
    return request.app.state.datasets.record(dataset_id)["features"]


@router.post("/{dataset_id}/validate", response_model=DatasetRecord)
def validate(dataset_id: UUID, payload: Confirmation, request: Request):
    try:
        return request.app.state.datasets.confirm(dataset_id, payload.requirements, payload.approved)
    except EngineError as error:
        raise DatasetError("The CSV is malformed or exceeds processing limits.") from error


@router.post("/{dataset_id}/select", response_model=dict[str, str])
def select(dataset_id: UUID, payload: Selection, request: Request):
    request.app.state.datasets.select(payload.search_id, dataset_id, payload.license_reviewed)
    return {"id": str(dataset_id), "status": "selected"}


@router.post("/{dataset_id}/download", status_code=202, response_model=Job)
async def download(dataset_id: UUID, payload: Download, request: Request):
    engine = request.app.state.datasets
    engine.candidate(payload.search_id, dataset_id)
    run_id = uuid4()
    return engine.launch(run_id, lambda: engine.download(run_id, dataset_id, payload))


@router.delete("/{dataset_id}", status_code=204)
def delete(dataset_id: UUID, request: Request):
    request.app.state.datasets.delete(dataset_id)
    return Response(status_code=204)
