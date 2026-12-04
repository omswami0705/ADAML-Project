"""Expose local workflow lifecycle, evidence, diagrams and faculty inspection endpoints."""
import asyncio
from uuid import UUID

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from ..agents.workflow_agents import REGISTRY
from ..orchestrator.state import Answer, Input

router = APIRouter(prefix="/api/workflows")


@router.post("/projects", status_code=201)
async def create_project(request: Request):
    return request.app.state.workflows.create_project()


@router.post("/start", status_code=202)
async def start(payload: Input, request: Request):
    return request.app.state.workflows.start(payload)


@router.get("")
def listing(request: Request, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    return request.app.state.workflows.cache.list("run", offset, limit)


@router.get("/registry")
def registry():
    return {agent.value: {"description": title, "inputs": inputs, "outputs": outputs, "tools": tools, "timeout_seconds": timeout}
            for agent, (title, inputs, outputs, tools, timeout) in REGISTRY.items()}


@router.get("/{run_id}")
@router.get("/{run_id}/status")
def status(run_id: UUID, request: Request):
    return request.app.state.workflows.status(run_id)


@router.get("/{run_id}/state")
async def state(run_id: UUID, request: Request):
    return await request.app.state.workflows.state(run_id)


@router.get("/{run_id}/dataset")
async def selected_dataset(run_id: UUID, request: Request):
    current = await state(run_id, request)
    selected = current.data.get("dataset", {}).get("id") or current.data.get("requirements", {}).get("dataset_id")
    if not selected:
        return None
    engine = request.app.state.datasets
    dataset_id = UUID(selected)
    dataset = engine.record(dataset_id)
    fields = ("id", "run_id", "ready", "metadata", "validation")
    return {"dataset": {name: dataset[name] for name in fields}, "profile": engine.read_report(dataset_id, "profile")}


@router.get("/{run_id}/interactions")
async def interactions(run_id: UUID, request: Request):
    current = await state(run_id, request)
    return {"pending": current.pending, "history": current.interactions}


@router.post("/{run_id}/interactions/{interaction_id}/respond", status_code=202)
async def respond(run_id: UUID, interaction_id: UUID, payload: Answer, request: Request):
    await request.app.state.workflows.respond(run_id, interaction_id, payload)
    return status(run_id, request)


@router.post("/{run_id}/retry", status_code=202)
async def retry(run_id: UUID, request: Request):
    await request.app.state.workflows.retry(run_id)
    return status(run_id, request)


@router.post("/{run_id}/resume", status_code=202)
async def resume(run_id: UUID, request: Request):
    await request.app.state.workflows.resume(run_id)
    return status(run_id, request)


@router.post("/{run_id}/cancel")
async def cancel(run_id: UUID, request: Request):
    await request.app.state.workflows.cancel(run_id)
    return status(run_id, request)


@router.get("/{run_id}/agents")
async def agents(run_id: UUID, request: Request):
    current = await state(run_id, request)
    return {agent.value: current.agents.get(agent.value, {"status": "pending"}) for agent in REGISTRY}


@router.get("/{run_id}/agents/{agent_id}")
async def agent(run_id: UUID, agent_id: str, request: Request):
    from ..orchestrator.manager import WorkflowError
    results = await agents(run_id, request)
    if agent_id not in results:
        raise WorkflowError("Unknown agent.", 404)
    return results[agent_id]


@router.get("/{run_id}/events")
def events(run_id: UUID, request: Request, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)):
    return request.app.state.workflows.events(run_id, offset, limit)


@router.get("/{run_id}/artifacts")
def artifacts(run_id: UUID, request: Request):
    from ..ml_engine.jobs import run_directory
    manager = request.app.state.workflows
    manager.status(run_id)
    folder = run_directory(manager.workspace, run_id)
    return {"files": [path.relative_to(folder).as_posix() for path in sorted(folder.glob("*/*"))
                      if path.is_file() and path.resolve() == path]}


@router.get("/{run_id}/graph")
def graph(run_id: UUID, request: Request):
    manager = request.app.state.workflows
    manager.status(run_id)
    return manager.diagram(run_id)


@router.get("/{run_id}/inspector", response_class=HTMLResponse)
async def inspector(run_id: UUID, request: Request):
    from ..orchestrator.report import report
    manager = request.app.state.workflows
    current = await manager.state(run_id)
    html = await asyncio.to_thread(report, manager, current)
    return HTMLResponse(html)
