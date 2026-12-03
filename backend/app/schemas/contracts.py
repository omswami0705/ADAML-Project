"""Define Pydantic inputs and outputs for each future specialized agent."""
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue

from .project import DatasetRef, ProjectState, Requirements


class RequirementInput(BaseModel):
    prompt: str
    answers: dict[str, str] = Field(default_factory=dict)


class RequirementOutput(BaseModel):
    requirements: Requirements | None = None
    questions: list[str] = Field(default_factory=list)


class ResourceInput(BaseModel):
    workspace: Path


class ResourceOutput(BaseModel):
    cpu_threads: int
    available_ram_bytes: int
    available_storage_bytes: int
    gpu_names: list[str] = Field(default_factory=list)
    training_limits: dict[str, JsonValue] = Field(default_factory=dict)


class DatasetInput(BaseModel):
    requirements: Requirements
    resources: ResourceOutput
    uploaded: DatasetRef | None = None


class DatasetCandidate(BaseModel):
    dataset: DatasetRef
    suitability: float | None = Field(default=None, ge=0, le=100)


class DatasetOutput(BaseModel):
    selected: DatasetRef | None = None
    candidates: list[DatasetCandidate] = Field(default_factory=list)
    validation_issues: list[str] = Field(default_factory=list)


class EngineeringInput(BaseModel):
    dataset: DatasetRef
    requirements: Requirements


class EngineeringOutput(BaseModel):
    prepared_data: Path
    report: Path


class SelectionInput(BaseModel):
    requirements: Requirements
    data: EngineeringOutput
    resources: ResourceOutput


class ModelCandidate(BaseModel):
    algorithm: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class SelectionOutput(BaseModel):
    models: list[ModelCandidate]


class TrainingInput(BaseModel):
    data: EngineeringOutput
    selection: SelectionOutput
    resources: ResourceOutput


class TrainingOutput(BaseModel):
    artifacts: dict[str, Path]


class EvaluationInput(BaseModel):
    requirements: Requirements
    data: EngineeringOutput
    training: TrainingOutput


class EvaluationOutput(BaseModel):
    metrics: dict[str, dict[str, float]]
    recommended_model: str
    visualizations: list[Path] = Field(default_factory=list)


class DevelopmentInput(BaseModel):
    project: ProjectState
    training: TrainingOutput
    evaluation: EvaluationOutput


class DevelopmentOutput(BaseModel):
    export_directory: Path


class AgentContext(BaseModel):
    run_id: UUID
    input_source: str
    output_destination: str
