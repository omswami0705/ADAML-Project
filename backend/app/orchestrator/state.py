"""Define the durable Phase 7 workflow, human decisions and validated agent updates."""
from typing import Literal, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..ml_engine.config import Preprocessing
from ..schemas.project import ProblemType


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=3000)
    project_id: UUID | None = None
    problem_type: ProblemType | None = None
    target: str | None = Field(None, max_length=200)
    dataset_id: UUID | None = None
    search: bool = False
    use_llm: bool = True
    guided: bool = False
    customize_preview: bool = False
    optimize: bool = False
    dspm_model_id: UUID | None = None
    allow_experimental_dspm: bool = False


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool
    problem_type: ProblemType | None = None
    target: str | None = Field(None, max_length=200)
    dataset_id: UUID | None = None
    candidate_id: UUID | None = None
    member: str | None = Field(None, max_length=512)
    search: bool = False
    synthetic: bool = False
    preprocessing: Preprocessing | None = None


class Interaction(BaseModel):
    id: UUID
    agent: str
    kind: Literal["requirements", "dataset", "acquisition", "preprocessing", "training", "resources"]
    question: str
    options: list[dict[str, JsonValue]] = Field(default_factory=list)


class Run(BaseModel):
    version: Literal["1"] = "1"
    project_id: UUID
    run_id: UUID
    input: Input
    status: Literal["created", "running", "waiting_for_user", "paused", "completed", "failed", "cancelled"] = "created"
    data: dict[str, JsonValue] = Field(default_factory=dict)
    agents: dict[str, JsonValue] = Field(default_factory=dict)
    interactions: list[dict[str, JsonValue]] = Field(default_factory=list)
    pending: Interaction | None = None
    answer: Answer | None = None
    error: str | None = None
    next_node: str = "requirements"
    retries: int = 0


class GraphState(TypedDict):
    run: dict
