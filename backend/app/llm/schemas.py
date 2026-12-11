"""Define bounded and typed ADAML generation, clarification and tool contracts."""
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..schemas.project import ProblemType


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Task(StrEnum):
    REQUIREMENTS = "requirement_analysis"
    CLASSIFY = "problem_type"
    CLARIFY = "clarification"
    RECOMMEND = "model_recommendation"
    EVALUATION = "evaluation_explanation"
    DSPM = "dspm_explanation"
    CODE = "code_generation"
    DEBUG = "debugging"


class Generate(Strict):
    prompt: str = Field(min_length=1, max_length=4500)
    context: dict[str, JsonValue] = Field(default_factory=dict, max_length=24)
    project_id: UUID | None = None
    run_id: UUID | None = None
    conversation_id: UUID | None = None
    cpu: bool = False


class Requirements(Strict):
    project_title: str = Field(min_length=1, max_length=160)
    problem_statement: str = Field(min_length=1, max_length=800)
    problem_type: ProblemType | Literal["unknown", "unsupported"]
    domain: str | None = None
    target_description: str | None = None
    expected_features: list[str] = Field(default_factory=list, max_length=20)
    dataset_search_queries: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=5)
    dataset_provided: bool | None = None
    data_format: Literal["csv"] = "csv"
    training_location: Literal["local"] = "local"
    preferred_metrics: list[str] = Field(default_factory=list, max_length=8)
    explicit_requirements: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=12)


class Question(Strict):
    key: Literal["problem_type", "target", "dataset", "metric"]
    question: str = Field(min_length=5, max_length=200)
    reason: str = Field(min_length=5, max_length=200)
    options: list[str] = Field(default_factory=list, max_length=5)


class Clarifications(Strict):
    questions: list[Question] = Field(max_length=4)


class Recommendation(Strict):
    algorithm: str
    reason: str
    limitations: list[str] = Field(default_factory=list, max_length=5)


class Recommendations(Strict):
    recommendations: list[Recommendation] = Field(min_length=1, max_length=3)


class Explanation(Strict):
    summary: str = Field(min_length=5, max_length=1400)
    limitations: list[str] = Field(default_factory=list, max_length=6)


class DSPMExplanation(Strict):
    positive_factors: list[str] = Field(max_length=4)
    negative_factors: list[str] = Field(max_length=4)


class Code(Strict):
    filename: str = Field(max_length=80)
    language: Literal["python", "markdown"]
    purpose: str
    dependencies: list[str] = Field(max_length=15)
    code: str = Field(min_length=1, max_length=8000)
    assumptions: list[str] = Field(default_factory=list, max_length=8)
    warnings: list[str] = Field(default_factory=list, max_length=8)


class ToolCall(Strict):
    name: str = Field(max_length=60)
    arguments: dict[str, JsonValue] = Field(default_factory=dict, max_length=20)
    confirmation_id: UUID | None = None


class Decision(Strict):
    state: Literal["approved", "rejected"]
    response: str = Field(min_length=1, max_length=500)
