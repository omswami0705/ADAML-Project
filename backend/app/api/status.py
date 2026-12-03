"""Expose health and a WebSocket connection event for the desktop shell."""
from fastapi import APIRouter, WebSocket

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"service": "adaml", "status": "ok"}


@router.websocket("/ws")
async def status_socket(socket: WebSocket) -> None:
    # Chromium sends file:// from the packaged Electron renderer.
    if socket.headers.get("origin") not in (None, "null", "file://"):
        await socket.close(code=1008)
        return
    await socket.accept()
    await socket.send_json({"type": "connection_status", "status": "connected"})
    while (await socket.receive())["type"] != "websocket.disconnect":
        pass
