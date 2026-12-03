"""Define serializable Pydantic state for local tabular ML projects and runs."""
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class ProblemType(StrEnum):
    BINARY = "binary_classification"
    MULTICLASS = "multiclass_classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"


class RunStatus(StrEnum):
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting_for_input"
    COMPLETE = "complete"
    FAILED = "failed"


class Requirements(BaseModel):
    prompt: str
    problem_type: ProblemType | None = None
    expected_inputs: list[str] = Field(default_factory=list)
    expected_output: str | None = None


class DatasetRef(BaseModel):
    source: str
    location: str
    target_column: str | None = None


class ProjectState(BaseModel):
    project_id: UUID = Field(default_factory=uuid4)
    run_id: UUID = Field(default_factory=uuid4)
    status: RunStatus = RunStatus.READY
    requirements: Requirements | None = None
    dataset: DatasetRef | None = None
