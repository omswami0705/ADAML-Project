"""Expose run-scoped project archives and bounded previews of generated text files."""
import asyncio
import json
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from ..agents.base import AgentName
from ..observability.inspection import snapshot
from ..project_export import ExportOptions, create_export, managed
from ..orchestrator.manager import WorkflowError

router = APIRouter(prefix="/api/workflows")


async def export_root(request, run_id):
    manager = request.app.state.workflows
    state = await manager.state(run_id)
    root = manager.workspace.resolve()
    return manager, state, managed(root, root / "exports" / str(state.project_id))


def get_export(root, run_id, export_id):
    folder = managed(root, root / str(export_id))
    path = managed(root, folder / "export_manifest.json")
    if not path.is_file():
        raise HTTPException(404, "Export not found.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["run_id"] != str(run_id):
        raise HTTPException(404, "Export not found.")
    return folder, manifest


@router.post("/{run_id}/exports", status_code=201)
async def generate(run_id: UUID, options: ExportOptions, request: Request):
    manager, state, _ = await export_root(request, run_id)
    if manager.status(run_id)["status"] != "completed":
        raise WorkflowError("Complete training and evaluation before exporting.")
    if run_id in request.app.state.export_jobs or request.app.state.export_jobs:
        raise WorkflowError("Another export is already in progress.")
    request.app.state.export_jobs.add(run_id)
    manager.emit(state, "export.started", AgentName.DEVELOPMENT)
    try:
        record = request.app.state.datasets.record(UUID(state.data["dataset"]["id"]))
        trace = await snapshot(manager, request.app.state.observations, run_id) if options.include_trace else None
        manifest = await asyncio.to_thread(
            create_export, manager.workspace, state, manager.agents.ml_request(state), options, record, trace,
        )
        manager.emit(state, "export.completed", AgentName.DEVELOPMENT, export_id=manifest["export_id"],
                     training_run_id=manifest["training_run_id"], zip_sha256=manifest["zip_sha256"],
                     zip_bytes=manifest["zip_bytes"], file_count=len(manifest["files"]))
        return manifest
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    except OSError:
        logging.getLogger(__name__).exception("Export storage failed")
        raise HTTPException(500, "The export could not be written. Check local storage.") from None
    finally:
        request.app.state.export_jobs.discard(run_id)


@router.get("/{run_id}/exports")
async def exports(run_id: UUID, request: Request):
    _, _, root = await export_root(request, run_id)
    results = []
    for folder in sorted(root.iterdir(), key=lambda path: path.name) if root.is_dir() else []:
        try:
            _, manifest = get_export(root, run_id, UUID(folder.name))
            results.append(manifest)
        except (ValueError, HTTPException):
            continue
    return results


@router.get("/{run_id}/exports/{export_id}/manifest")
async def manifest(run_id: UUID, export_id: UUID, request: Request):
    _, _, root = await export_root(request, run_id)
    return get_export(root, run_id, export_id)[1]


@router.get("/{run_id}/exports/{export_id}/files/{file_id}")
async def preview(run_id: UUID, export_id: UUID, file_id: int, request: Request):
    _, _, root = await export_root(request, run_id)
    folder, listing = get_export(root, run_id, export_id)
    entry = next((item for item in listing["files"] if item["id"] == file_id), None)
    if entry is None:
        raise HTTPException(404, "Generated file not found.")
    path = managed(folder, folder / "generated_project" / entry["path"])
    if path.suffix not in {".py", ".md", ".json", ".txt", ".html", ".ipynb"} or path.stat().st_size > 256 * 1024:
        raise HTTPException(415, "This generated file is available in the ZIP.")
    return {"path": entry["path"], "content": path.read_text(encoding="utf-8")}


@router.get("/{run_id}/exports/{export_id}/download")
async def download(run_id: UUID, export_id: UUID, request: Request):
    _, _, root = await export_root(request, run_id)
    folder, _ = get_export(root, run_id, export_id)
    return FileResponse(managed(folder, folder / "generated_project.zip"), filename="adaml-project.zip", media_type="application/zip")
