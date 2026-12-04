"""Expose ADAML's local read-only inspection, replay and faculty export routes."""
import asyncio
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from ..observability.inspection import read_evidence, replay, snapshot
from ..observability.store import Event
from ..ml_engine.jobs import run_directory

router = APIRouter(prefix="/api/inspection")
SECTIONS = {"overview", "timeline", "agents", "communications", "communication-graph", "data-flow", "artifacts",
            "state", "decisions", "tools", "llm-invocations", "statistics", "dspm", "training"}


def services(request):
    return request.app.state.workflows, request.app.state.observations


@router.get("/runs")
def runs(request: Request, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)):
    return request.app.state.workflows.cache.list("run", offset, limit)


@router.get("/runs/{run_id}/events", response_model=list[Event])
def events(run_id: UUID, request: Request, after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500),
           kind: str | None = Query(None, max_length=100), agent: str | None = Query(None, max_length=60)):
    manager, store = services(request)
    manager.status(run_id)
    return store.events(run_id, after, limit, kind, agent)


@router.get("/runs/{run_id}/replay")
def replay_run(run_id: UUID, request: Request, after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)):
    return replay(events(run_id, request, after, limit, None, None), after, limit)


@router.get("/runs/{run_id}/snapshot")
async def overview(run_id: UUID, request: Request):
    return await snapshot(*services(request), run_id)


@router.get("/runs/{run_id}/state/history")
@router.get("/runs/{run_id}/state/diff")
async def history(run_id: UUID, request: Request):
    return (await overview(run_id, request))["state_history"]


@router.get("/runs/{run_id}/agents/{agent_id}")
@router.get("/runs/{run_id}/agents/{agent_id}/executions")
async def executions(run_id: UUID, agent_id: str, request: Request):
    agents = (await overview(run_id, request))["agents"]
    if agent_id not in agents:
        raise HTTPException(404, "Unknown agent.")
    return agents[agent_id]


@router.get("/runs/{run_id}/artifacts/{artifact_id}")
@router.get("/runs/{run_id}/artifacts/{artifact_id}/lineage")
async def artifact(run_id: UUID, artifact_id: UUID, request: Request):
    data = await overview(run_id, request)
    item = next((item for item in data["artifacts"] if item["id"] == str(artifact_id)), None)
    if item is None:
        raise HTTPException(404, "Artifact is unavailable for this run.")
    manager, _ = services(request)
    reference = item["reference"]
    if item["source"] == "referenced_ml_run":
        _, identifier, name = reference.split("/")
        path = run_directory(manager.workspace, UUID(identifier)) / name
    else:
        path = run_directory(manager.workspace, run_id).joinpath(*reference.split("/"))
    return {**item, "evidence": read_evidence(path)}


@router.get("/runs/{run_id}/visualizations")
def visualizations(run_id: UUID, request: Request):
    manager, _ = services(request)
    manager.status(run_id)
    path = run_directory(manager.workspace, run_id) / "inspection/visualizations.json"
    return read_evidence(path) or {}


@router.get("/runs/{run_id}/faculty", response_class=HTMLResponse)
async def faculty(run_id: UUID, request: Request):
    from ..observability.report import export
    data = await overview(run_id, request)
    folder = run_directory(services(request)[0].workspace, run_id)
    return HTMLResponse(await asyncio.to_thread(export, folder, data))


@router.get("/runs/{run_id}/{section}")
async def section(run_id: UUID, section: str, request: Request):
    if section not in SECTIONS:
        raise HTTPException(404, "Unknown inspection view.")
    return (await overview(run_id, request))[section.replace("-", "_")]
