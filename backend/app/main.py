"""Initialize the local FastAPI service and supervise its ADAML ML worker lifecycle."""
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .api.ml import router as ml_router
from .api.status import router as status_router
from .core.config import Settings
from .ml_engine.jobs import RunManager


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ml = RunManager(config.workspace_path)
        try:
            yield
        finally:
            await run_in_threadpool(app.state.ml.close)

    app = FastAPI(title="ADAML", version="0.2.0", lifespan=lifespan)
    app.include_router(status_router)
    app.include_router(ml_router)

    @app.middleware("http")
    async def protect_ml_routes(request: Request, call_next):
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        if request.url.path.startswith("/api/ml/") and (
            request.url.hostname not in {"localhost", "127.0.0.1", "::1"} or
            request.headers.get("origin") not in (None, "file://", same_origin)
        ):
            return JSONResponse(
                {"detail": {"code": "local_only", "message": "ML requests must originate locally."}},
                status_code=403,
            )
        return await call_next(request)

    return app


app = create_app()


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=Settings().port)


if __name__ == "__main__":
    main()
