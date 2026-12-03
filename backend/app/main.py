"""Initialize the local FastAPI service and supervise its ADAML ML worker lifecycle."""
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .api.ml import router as ml_router
from .api.datasets import router as dataset_router
from .api.dspm import router as dspm_router
from .api.dspm_models import router as dspm_models_router
from .api.status import router as status_router
from .core.config import Settings
from .dataset_engine.engine import DatasetEngine
from .dataset_engine.storage import DatasetError
from .dspm.model_jobs import ModelJobs
from .ml_engine.config import Limits
from .ml_engine.jobs import RunManager


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ml = RunManager(config.workspace_path)
        app.state.dspm_jobs = ModelJobs(app.state.dspm_root)
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            app.state.datasets = DatasetEngine(
                config.workspace_path, client, Limits(max_file_mb=config.dataset_max_file_mb),
                ttl=config.dataset_cache_seconds,
            )
            try:
                yield
            finally:
                await app.state.dspm_jobs.close()
                await app.state.datasets.close()
                await run_in_threadpool(app.state.ml.close)

    app = FastAPI(title="ADAML", version="0.2.0", lifespan=lifespan)
    app.state.dspm_root = config.workspace_path.resolve() / "dspm"
    app.include_router(status_router)
    app.include_router(ml_router)
    app.include_router(dataset_router)
    app.include_router(dspm_router)
    app.include_router(dspm_models_router)

    @app.exception_handler(DatasetError)
    async def dataset_error(_request: Request, error: DatasetError):
        return JSONResponse({"detail": {"code": "dataset_error", "message": str(error), **error.details}},
                            status_code=error.status)

    @app.middleware("http")
    async def protect_local_routes(request: Request, call_next):
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        if request.url.path.startswith(("/api/ml/", "/api/datasets/", "/api/dspm/")) and (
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
    uvicorn.run(app, host="127.0.0.1", port=Settings().port)


if __name__ == "__main__":
    main()
