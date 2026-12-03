"""Initialize FastAPI routes and launch Uvicorn on IPv4 loopback."""
import uvicorn
from fastapi import FastAPI

from .api.status import router
from .core.config import Settings

app = FastAPI(title="ADAML", version="0.1.0")
app.include_router(router)


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=Settings().port)


if __name__ == "__main__":
    main()
