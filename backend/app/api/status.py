"""Serve desktop health and stream a requested ADAML run's observable progress via WebSocket."""
import asyncio
import json
from contextlib import closing
from pathlib import Path
from uuid import UUID

from fastapi.responses import JSONResponse
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from ..dspm.model_registry import versions
from ..ml_engine.config import EngineError
from ..ml_engine.jobs import run_directory

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"service": "adaml", "status": "ok"}


@router.get("/api/health/readiness")
def readiness(request: Request):
    """Check critical workspace services without contacting optional providers."""
    state = request.app.state
    database = False
    try:
        with closing(state.observations.connect()) as connection:
            database = connection.execute("SELECT 1").fetchone() == (1,)
    except Exception:
        pass
    checks = {
        "database": database,
        "workspace": state.config.workspace_path.is_dir(),
        "ml_engine": hasattr(state, "ml"),
    }
    return JSONResponse(
        {"service": "adaml", "version": request.app.version, "desktop_api": 1, "checks": checks},
        status_code=200 if all(checks.values()) else 503,
    )


@router.get("/api/health/dependencies")
async def dependencies(request: Request):
    """Describe configuration and optional services without returning credentials."""
    state = request.app.state
    config = state.config
    llm, providers, models = await asyncio.gather(
        state.llm.inventory(), state.datasets.provider_status(),
        run_in_threadpool(versions, state.dspm_root), return_exceptions=True,
    )
    return {
        "workspace": str(config.workspace_path.resolve()),
        "trace_retention_days": config.llm_trace_days,
        "dataset_upload_limit_mb": config.dataset_max_file_mb,
        "ollama": llm if isinstance(llm, dict) else {"available": False, "models": []},
        "providers": providers if isinstance(providers, list) else [],
        "dspm_models": [
            {name: model.get(name) for name in ("model_id", "readiness", "feature_schema_version", "algorithm")}
            for model in (models if isinstance(models, list) else [])
        ],
    }


def read_events(path: Path, offset: int):
    events = []
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(offset)
            for _ in range(100):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                events.append(json.loads(line))
                offset = stream.tell()
    return events, offset


@router.websocket("/ws")
async def status_socket(socket: WebSocket, run_id: UUID | None = None, dataset_run_id: UUID | None = None,
                        dspm_run_id: UUID | None = None, llm_invocation_id: UUID | None = None,
                        workflow_run_id: UUID | None = None, inspection_run_id: UUID | None = None,
                        after: int = 0) -> None:
    # Chromium sends file:// from the packaged Electron renderer.
    if socket.headers.get("origin") not in (None, "null", "file://"):
        await socket.close(code=1008)
        return
    if any(item is not None for item in (run_id, dataset_run_id, dspm_run_id, llm_invocation_id, workflow_run_id, inspection_run_id)) and (
        socket.url.hostname not in {"localhost", "127.0.0.1", "::1"} or
        socket.headers.get("origin") == "null"
    ):
        await socket.close(code=1008)
        return

    await socket.accept()
    await socket.send_json({"type": "connection_status", "status": "connected"})
    if inspection_run_id is not None:
        await stream_inspection(socket, inspection_run_id, max(0, after))
        return
    if workflow_run_id is not None:
        await stream_workflow(socket, workflow_run_id)
        return
    if llm_invocation_id is not None:
        await stream_llm(socket, llm_invocation_id)
        return
    if dspm_run_id is not None:
        await stream_dspm(socket, dspm_run_id)
        return
    if dataset_run_id is not None:
        await stream_dataset(socket, dataset_run_id)
        return
    if run_id is None:
        while (await socket.receive())["type"] != "websocket.disconnect":
            pass
        return
    try:
        manager = socket.app.state.ml
        trace = run_directory(manager.workspace, run_id) / "events.jsonl"
        offset = 0
        while True:
            state = await run_in_threadpool(manager.status, run_id)
            events, offset = await run_in_threadpool(read_events, trace, offset)
            for event in events:
                await socket.send_json({
                    "type": "ml_progress", "run_id": str(run_id),
                    **{key: event[key] for key in ("agent", "operation", "duration_ms", "timestamp", "tool_result", "error")},
                })
            if len(events) == 100:
                continue
            if state.status != "running":
                await socket.send_json({"type": "ml_status", **state.model_dump(mode="json")})
                await socket.close()
                return
            try:
                message = await asyncio.wait_for(socket.receive(), timeout=0.25)
                if message["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                pass
    except (EngineError, FileNotFoundError):
        await socket.send_json({"type": "ml_error", "code": "run_not_found"})
        await socket.close(code=1008)
    except WebSocketDisconnect:
        return


async def stream_dataset(socket: WebSocket, run_id: UUID):
    engine = socket.app.state.datasets
    offset = 0
    try:
        directory = run_directory(engine.workspace, run_id)
        while True:
            state = await run_in_threadpool(engine.job, run_id)
            events, offset = await run_in_threadpool(read_events, directory / "events.jsonl", offset)
            for event in events:
                if event["agent"] == "dataset":
                    await socket.send_json({
                        "type": event["operation"], "run_id": str(run_id),
                        "timestamp": event["timestamp"], **event["tool_result"],
                    })
            if len(events) == 100:
                continue
            if not state or state["status"] != "running":
                await socket.send_json({"type": "dataset.status", "run_id": str(run_id),
                                        "status": state["status"] if state else "complete" if offset else "unknown"})
                await socket.close()
                return
            try:
                message = await asyncio.wait_for(socket.receive(), timeout=0.25)
                if message["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                pass
    except (WebSocketDisconnect, EngineError):
        return


async def stream_dspm(socket: WebSocket, run_id: UUID):
    offset = 0
    try:
        directory = run_directory(socket.app.state.dspm_root.parent, run_id)
        while True:
            state = await run_in_threadpool(socket.app.state.dspm_jobs.status, run_id)
            events, offset = await run_in_threadpool(read_events, directory / "events.jsonl", offset)
            for event in events:
                if event["operation"].startswith("dspm."):
                    await socket.send_json({"type": event["operation"], "run_id": str(run_id),
                                            "timestamp": event["timestamp"], **(event["tool_result"] or {})})
            if len(events) == 100:
                continue
            if not state or state["status"] not in {"running", "cancelling"}:
                await socket.send_json({"type": "dspm.status", "run_id": str(run_id),
                                        "status": state["status"] if state else "complete" if offset else "unknown"})
                await socket.close()
                return
            try:
                message = await asyncio.wait_for(socket.receive(), timeout=0.25)
                if message["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                pass
    except (WebSocketDisconnect, EngineError, ValueError):
        return


async def stream_llm(socket: WebSocket, identifier: UUID):
    layer = socket.app.state.llm
    invocation = layer.cache.get("invocation", identifier)
    if not invocation:
        await socket.close(code=1008)
        return
    run_id = UUID(invocation["run_id"])
    directory = run_directory(layer.workspace, run_id)
    offset = 0
    try:
        while True:
            events, offset = await run_in_threadpool(read_events, directory / "events.jsonl", offset)
            for event in events:
                info = event.get("tool_result")
                if event["operation"].startswith("llm.") and isinstance(info, dict) and info.get("invocation_id") == str(identifier):
                    await socket.send_json({"type": event["operation"], "run_id": str(run_id),
                                            "timestamp": event["timestamp"], **info})
                    if event["operation"] == "llm.request.completed":
                        await socket.close()
                        return
            if len(events) == 100:
                continue
            try:
                message = await asyncio.wait_for(socket.receive(), timeout=0.3)
                if message["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                continue
    except WebSocketDisconnect:
        return


async def stream_workflow(socket: WebSocket, identifier: UUID):
    from ..orchestrator.manager import WorkflowError

    manager = socket.app.state.workflows
    offset = 0
    try:
        while True:
            state = manager.status(identifier)
            events = await run_in_threadpool(manager.events, identifier, offset)
            offset += len(events)
            for row in events:
                await socket.send_json({"type": row["operation"], "run_id": str(identifier),
                    "timestamp": row["timestamp"], **(row["tool_result"] or {})})
            if len(events) == 100:
                continue
            if state["status"] not in {"created", "running"}:
                await socket.send_json({"type": "workflow.status", **state})
                await socket.close()
                return
            try:
                if (await asyncio.wait_for(socket.receive(), timeout=0.25))["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                continue
    except WorkflowError:
        await socket.close(code=1008)
    except WebSocketDisconnect:
        return


async def stream_inspection(socket: WebSocket, identifier: UUID, after: int):
    from ..orchestrator.manager import WorkflowError
    manager, store = socket.app.state.workflows, socket.app.state.observations
    try:
        while True:
            status = manager.status(identifier)
            rows = await run_in_threadpool(store.events, identifier, after)
            for row in rows:
                await socket.send_json({"type": "inspection.event", **row})
                after = row["sequence_number"]
            if len(rows) == 100:
                continue
            if status["status"] in {"completed", "cancelled"}:
                await socket.send_json({"type": "inspection.status", **status, "sequence": after})
                await socket.close()
                return
            try:
                if (await asyncio.wait_for(socket.receive(), timeout=.35))["type"] == "websocket.disconnect":
                    return
            except TimeoutError:
                pass
    except WorkflowError:
        await socket.close(code=1008)
    except WebSocketDisconnect:
        return
