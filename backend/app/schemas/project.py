"""Define serializable Pydantic state for local tabular ML projects and runs."""
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, JsonValue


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


class DatasetWorkflow(BaseModel):
    mode: Literal["upload", "discovery", "synthetic"] | None = None
    search_id: UUID | None = None
    queries: list[str] = Field(default_factory=list)
    candidates: list[dict[str, JsonValue]] = Field(default_factory=list)
    selected_id: UUID | None = None
    acquired_id: UUID | None = None
    relative_path: str | None = None
    target_column: str | None = None
    metadata: dict[str, JsonValue] | None = None
    validation: dict[str, JsonValue] | None = None
    profile: dict[str, JsonValue] | None = None
    clarification_required: bool = False
    ready: bool = False


class IntelligenceState(BaseModel):
    original_prompt: str | None = None
    structured_requirements: dict[str, JsonValue] | None = None
    confirmed_requirements: dict[str, JsonValue] | None = None
    assumptions: list[str] = Field(default_factory=list)
    pending_questions: list[dict[str, JsonValue]] = Field(default_factory=list)
    answers: dict[str, JsonValue] = Field(default_factory=dict)
    resource_profile: dict[str, JsonValue] | None = None
    model_recommendations: list[dict[str, JsonValue]] = Field(default_factory=list)
    evaluation_results: dict[str, JsonValue] | None = None
    invocation_ids: list[UUID] = Field(default_factory=list)
    tool_invocation_ids: list[UUID] = Field(default_factory=list)
    generated_code_references: list[str] = Field(default_factory=list)


class ProjectState(BaseModel):
    project_id: UUID = Field(default_factory=uuid4)
    run_id: UUID = Field(default_factory=uuid4)
    status: RunStatus = RunStatus.READY
    requirements: Requirements | None = None
    dataset: DatasetRef | None = None
    dataset_workflow: DatasetWorkflow | None = None
    intelligence: IntelligenceState | None = None
