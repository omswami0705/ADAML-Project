"""Define versioned preparation and future prediction-explanation contracts for DSPM."""
from datetime import datetime, timezone
from math import isclose
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..dataset_engine.schemas import Metadata, Requirements

VERSION = "1.0"
RUBRIC = "1.0"
MODEL = "nomic-embed-text:latest"
BASELINE_LABEL = "Rule-based baseline score — not trained DSPM prediction."


def utc():
    return datetime.now(timezone.utc).isoformat()


class Problem(BaseModel):
    problem_id: str = Field(pattern=r"^PROB_[0-9]{3}$")
    problem_family_id: str
    title: str
    requirements: Requirements
    target_description: str | None
    minimum_rows: int
    required_format: Literal["csv"] = "csv"
    generation_method: Literal["structured_scenario_templates"] = "structured_scenario_templates"
    review_status: Literal["pending"] = "pending"


class CatalogRecord(BaseModel):
    metadata: Metadata
    retrieved_at: str
    evidence: dict[str, dict[str, str]]
    duplicate_group: str


class Pair(BaseModel):
    pair_id: str = Field(pattern=r"^PAIR_[0-9a-f]{16}$")
    problem_id: str = Field(pattern=r"^PROB_[0-9]{3}$")
    dataset_id: str
    provider: str
    method: str
    search_query: str
    category: str
    generated_at: str


class Annotation(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    pair_id: str = Field(pattern=r"^PAIR_[0-9a-f]{16}$")
    suitability_score: float = Field(ge=0, le=100, allow_inf_nan=False)
    explanation: str = Field(min_length=12, max_length=3000)
    reviewer_id: str = Field(min_length=2, max_length=100)
    source: Literal["human", "provisional", "weak"] = "human"
    review_status: Literal["reviewed", "provisional", "weak"] = "reviewed"
    confidence: float | None = Field(None, ge=0, le=1, allow_inf_nan=False)
    model_or_rule: str | None = None
    timestamp: str | None = None


class FutureContribution(BaseModel):
    feature: str
    contribution: float


class FutureExplanation(BaseModel):
    dataset_id: str
    model_name: str
    model_version: str
    feature_schema_version: str
    input_features: dict[str, float | None]
    base_prediction: float
    feature_contributions: list[FutureContribution]
    raw_prediction: float
    displayed_suitability_score: float = Field(ge=0, le=100)
    positive_factors: list[str]
    negative_factors: list[str]
    missing_information: list[str]
    explanation_method: str

    @model_validator(mode="after")
    def reconcile(self):
        expected = self.base_prediction + sum(item.contribution for item in self.feature_contributions)
        if not isclose(self.raw_prediction, expected, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Base value and contributions must reconstruct the raw prediction.")
        clipped = min(100, max(0, self.raw_prediction))
        if not isclose(self.displayed_suitability_score, clipped, abs_tol=1e-6):
            raise ValueError("Displayed score must equal the clipped raw prediction.")
        return self


class PredictionExplainer(Protocol):
    def explain(self, dataset_id: str, inputs: dict[str, float | None]) -> FutureExplanation: ...
