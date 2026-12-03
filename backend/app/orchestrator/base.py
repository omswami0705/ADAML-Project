"""Declare the workflow boundary for starting projects and resuming paused runs."""
from typing import Protocol
from uuid import UUID

from ..schemas.project import ProjectState


class Orchestrator(Protocol):
    async def start(self, project: ProjectState) -> ProjectState: ...

    async def resume(self, run_id: UUID, user_input: dict[str, str]) -> ProjectState: ...
