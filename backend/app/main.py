"""Initialize the local FastAPI service and supervise its ADAML ML worker lifecycle."""
from contextlib import asynccontextmanager
import os
import sys
from threading import Thread

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from starlette.concurrency import run_in_threadpool

from .api.ml import router as ml_router
from .api.datasets import router as dataset_router
from .api.dspm import router as dspm_router
from .api.dspm_models import router as dspm_models_router
from .api.status import router as status_router
from .api.llm import router as llm_router
from .api.workflows import router as workflow_router
from .api.inspection import router as inspection_router
from .api.exports import router as export_router
from .core.config import Settings
from .dataset_engine.engine import DatasetEngine
from .dataset_engine.storage import DatasetError
from .dataset_engine.providers import SearchBudget
from .dspm.model_jobs import ModelJobs
from .ml_engine.config import Limits
from .ml_engine.jobs import RunManager
from .llm.service import LLMError, LocalLLM
from .orchestrator.manager import WorkflowError, WorkflowManager
from .observability.store import Store


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ml = RunManager(config.workspace_path)
        app.state.dspm_jobs = ModelJobs(app.state.dspm_root)
        app.state.llm = LocalLLM(config.workspace_path, config.ollama_host, config.ollama_timeout_seconds,
                                 training_busy=lambda: bool(app.state.ml.active or app.state.dspm_jobs.active),
                                 trace_days=config.llm_trace_days, context_tokens=config.llm_context_tokens,
                                 output_tokens=config.llm_output_tokens)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            app.state.datasets = DatasetEngine(
                config.workspace_path, client, Limits(max_file_mb=config.dataset_max_file_mb),
                ttl=config.dataset_cache_seconds,
                search_budget=SearchBudget(queries=config.dataset_search_queries, pages=config.dataset_search_pages,
                    candidates=config.dataset_search_candidates, metadata=config.dataset_search_metadata,
                    request_seconds=config.dataset_search_request_seconds, retries=config.dataset_search_retries,
                    total_seconds=config.dataset_search_total_seconds),
            )
            checkpoint = config.workspace_path.resolve() / "workflows" / "checkpoints.sqlite3"
            if checkpoint.resolve() != checkpoint:
                raise ValueError("Workflow checkpoints must stay inside managed storage.")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
                app.state.workflows = WorkflowManager(app, saver)
                app.state.observations = Store(app.state.ml.workspace)
                try:
                    yield
                finally:
                    await app.state.workflows.close()
                    await app.state.llm.close()
                    await app.state.dspm_jobs.close()
                    await app.state.datasets.close()
                    await run_in_threadpool(app.state.ml.close)

    app = FastAPI(title="ADAML", version="0.2.0", lifespan=lifespan)
    app.state.config = config
    app.state.dspm_root = config.workspace_path.resolve() / "dspm"
    app.include_router(status_router)
    app.include_router(ml_router)
    app.include_router(dataset_router)
    app.include_router(dspm_router)
    app.include_router(dspm_models_router)
    app.include_router(llm_router)
    app.include_router(workflow_router)
    app.include_router(inspection_router)
    app.include_router(export_router)
    app.state.export_jobs = set()

    @app.exception_handler(WorkflowError)
    async def workflow_error(_request: Request, error: WorkflowError):
        return JSONResponse({"detail": {"code": "workflow_error", "message": str(error)}}, status_code=error.status)

    @app.exception_handler(LLMError)
    async def llm_error(_request: Request, error: LLMError):
        return JSONResponse({"detail": {"code": error.code, "message": str(error),
                            "invocation_id": str(error.invocation_id) if error.invocation_id else None}},
                            status_code=error.status)

    @app.exception_handler(DatasetError)
    async def dataset_error(_request: Request, error: DatasetError):
        return JSONResponse({"detail": {"code": "dataset_error", "message": str(error), **error.details}},
                            status_code=error.status)

    @app.middleware("http")
    async def protect_local_routes(request: Request, call_next):
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        if request.url.path.startswith(("/api/health", "/api/ml/", "/api/datasets/", "/api/dspm/", "/api/llm/", "/api/workflows", "/api/inspection")) and (
            request.url.hostname not in {"localhost", "127.0.0.1", "::1"} or
            request.headers.get("origin") not in (None, "file://", same_origin)
        ):
            return JSONResponse(
                {"detail": {"code": "local_only", "message": "Workspace requests must originate locally."}},
                status_code=403,
            )
        return await call_next(request)

    return app


app = create_app()


def main() -> None:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=Settings().port))
    if os.environ.get("ADAML_DESKTOP_CHILD") == "1":
        def monitor_parent():
            os.read(sys.stdin.fileno(), 1)
            server.should_exit = True

        Thread(target=monitor_parent, daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
