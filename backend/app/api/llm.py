"""Expose local ADAML Ollama generation, job control, tool approvals and trace inspection."""
import asyncio
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, JsonValue

from ..dspm.workflow import read_json
from ..llm.code_validation import validate_code
from ..llm.schemas import Decision, Generate, Requirements, Strict, Task, ToolCall
from ..llm.service import LLMError, MODELS, requirement_checks, sanitize
from ..llm.tools import decision, definitions, execute

router = APIRouter(prefix="/api/llm")


class Check(Strict):
    requirements: Requirements
    context: dict[str, JsonValue] = Field(default_factory=dict, max_length=24)


class CodeCheck(Strict):
    filename: str = Field(max_length=80)
    code: str = Field(min_length=1, max_length=8000)


class Similarity(Strict):
    left: str = Field(min_length=1, max_length=1400)
    right: str = Field(min_length=1, max_length=1400)


class Result(BaseModel):
    run_id: UUID
    invocation_id: UUID
    model: str | None
    output: dict[str, JsonValue]


@router.get("/status")
async def status(request: Request):
    layer = request.app.state.llm
    return {**await layer.inventory(), "inference_busy": layer.gate.locked(), "training_busy": layer.training_busy()}


@router.get("/models")
async def models(request: Request):
    return (await request.app.state.llm.inventory())["models"]


@router.get("/models/loaded")
async def loaded(request: Request):
    return (await request.app.state.llm.inventory())["loaded"]


@router.get("/models/{model}/info")
async def model_info(model: str, request: Request):
    if model not in MODELS:
        raise LLMError("model_not_allowed", "Only approved local models can be inspected.", 404)
    layer = request.app.state.llm
    inventory = await layer.inventory()
    listing = next(row for row in inventory["models"] if row["model"] == model)
    if not listing["installed"]:
        raise LLMError("model_missing", "The approved model is not installed.", 404)
    try:
        async with asyncio.timeout(5):
            info = await layer.client.show(model)
    except Exception:
        raise LLMError("model_info_unavailable", "Local model information could not be retrieved.", 503) from None
    details = info.details.model_dump(mode="json") if info.details is not None else None
    return {**listing, "details": details}


@router.post("/requirements/validate")
def requirements(payload: Check):
    return requirement_checks(payload.requirements, payload.context)


@router.post("/code/validate")
def code(payload: CodeCheck):
    return validate_code(payload.code, payload.filename, "markdown" if payload.filename.endswith(".md") else "python")


@router.post("/embeddings/similarity", response_model=Result)
async def similarity(payload: Similarity, request: Request):
    return await request.app.state.llm.similarity(payload.left, payload.right)


def attach_generation():
    routes = {
        "/requirements/analyze": Task.REQUIREMENTS, "/requirements/classify": Task.CLASSIFY,
        "/clarification/generate": Task.CLARIFY, "/models/recommend": Task.RECOMMEND,
        "/evaluation/explain": Task.EVALUATION, "/dspm/explain": Task.DSPM,
        "/code/generate": Task.CODE, "/code/debug": Task.DEBUG,
    }
    def endpoint(task):
        async def generate(payload: Generate, request: Request):
            return await request.app.state.llm.request(task, payload)
        return generate
    for path, task in routes.items():
        router.add_api_route(path, endpoint(task), methods=["POST"], name=task.value, response_model=Result)


attach_generation()


@router.post("/jobs/{task}", status_code=202)
async def jobs(task: Task, payload: Generate, request: Request):
    layer = request.app.state.llm
    if len(layer.owned_tasks) >= 5:
        raise LLMError("queue_full", "The local inference queue is full.", 429)
    invocation = layer.invocation(payload.run_id)
    identifier = invocation.invocation_id
    layer.cache.put("job", identifier, {"status": "running"})

    async def work():
        try:
            result = await layer.request(task, payload, invocation)
            state = {"status": "complete", "result": sanitize(result)}
        except asyncio.CancelledError:
            state = {"status": "cancelled"}
        except LLMError as error:
            state = {"status": "failed", "code": error.code, "message": str(error)}
        except Exception:
            state = {"status": "failed", "code": "local_error", "message": "The local job could not finish."}
        layer.cache.put("job", identifier, state)

    handle = asyncio.create_task(work())
    layer.owned_tasks[identifier] = handle
    handle.add_done_callback(lambda _handle: layer.owned_tasks.pop(identifier, None))
    return {"status": "running", "run_id": invocation.run_id, "invocation_id": identifier}


@router.get("/jobs/{identifier}")
def job_status(identifier: UUID, request: Request):
    layer = request.app.state.llm
    data = layer.cache.get("job", identifier)
    if not data:
        raise LLMError("job_not_found", "Local inference job was not found.", 404)
    if data["status"] == "running" and identifier not in layer.owned_tasks:
        return {"status": "interrupted"}
    return data


@router.post("/jobs/{identifier}/cancel", status_code=202)
async def cancel(identifier: UUID, request: Request):
    layer = request.app.state.llm
    task = layer.owned_tasks.get(identifier)
    if not task or task.done():
        raise LLMError("job_not_running", "Local inference job is no longer active.", 409)
    task.cancel()
    layer.cache.put("job", identifier, {"status": "cancelled"})
    return {"status": "cancelled"}


@router.post("/stream")
async def stream(payload: Generate, request: Request):
    layer = request.app.state.llm
    return StreamingResponse(layer.stream(payload), media_type="application/x-ndjson")


@router.get("/tools")
def tools():
    return definitions()


@router.post("/tools/execute", response_model=Result)
async def tool(payload: ToolCall, request: Request):
    return await execute(request.app.state.llm, payload, request)


@router.post("/confirmations/{identifier}")
async def confirm(identifier: UUID, payload: Decision, request: Request):
    return decision(request.app.state.llm, identifier, payload)


@router.get("/conversations/{identifier}")
def conversation(identifier: UUID, request: Request):
    return request.app.state.llm.conversation(identifier)


def trace_directory(layer, identifier):
    item = layer.cache.get("invocation", identifier)
    if not item or layer.expired(item):
        raise LLMError("trace_not_found", "Local inference trace was not found.", 404)
    run_id = UUID(item["run_id"])
    directory = layer.workspace / "runs" / str(run_id) / "llm" / str(identifier)
    if directory.resolve() != directory or not directory.is_dir():
        raise LLMError("trace_not_found", "Local inference trace has expired.", 404)
    return directory


@router.get("/traces/{identifier}")
def trace(identifier: UUID, request: Request):
    directory = trace_directory(request.app.state.llm, identifier)
    return {entry.stem: read_json(entry) for entry in directory.glob("*.json") if entry.resolve() == entry}


@router.get("/statistics")
def statistics(request: Request):
    from ..llm.report import records
    return records(request.app.state.llm)


@router.get("/visualizations")
def visualizations(request: Request):
    path = request.app.state.llm.workspace / "llm/visualizations.json"
    return read_json(path) if path.is_file() and path.resolve() == path else {}


@router.get("/inspector", response_class=HTMLResponse)
def inspector(request: Request):
    path = request.app.state.llm.workspace / "llm/reports/Local_LLM_Integration_Report.html"
    if not path.is_file() or path.resolve() != path:
        raise LLMError("report_missing", "Generate the local inspector report first.", 404)
    return HTMLResponse(path.read_text(encoding="utf-8"))
