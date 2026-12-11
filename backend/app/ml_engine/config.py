"""Validate engine requests, preprocessing choices and local resource limits with Pydantic."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..schemas.project import ProblemType


class EngineError(ValueError):
    """Report an actionable dataset or training error."""


class AcceptanceFailure(EngineError):
    """Mark an evaluated holdout as consumed and ineligible for retry."""


class Cancelled(EngineError):
    """Signal cooperative cancellation from the local worker."""


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_file_mb: int = Field(64, ge=1, le=512)
    max_memory_mb: int = Field(256, ge=1, le=2048)
    max_rows: int = Field(50_000, ge=12, le=250_000)
    max_columns: int = Field(150, ge=1, le=500)
    max_models: int = Field(3, ge=1, le=8)
    trials: int = Field(10, ge=1, le=30)
    folds: int = Field(3, ge=2, le=10)
    threads: int = Field(2, ge=1, le=4)
    timeout_seconds: float = Field(300, gt=0, le=3600)
    seed: int = Field(42, ge=0, le=2**32 - 1)


class Preprocessing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    numeric_imputation: Literal["mean", "median", "most_frequent", "constant"] = "median"
    categorical_imputation: Literal["most_frequent", "constant"] = "constant"
    scaling: Literal["auto", "standard", "minmax", "robust", "none"] = "auto"
    drop_duplicates: bool = True
    drop_columns: list[str] = Field(default_factory=list)
    date_columns: list[str] = Field(default_factory=list)
    ordinal_categories: dict[str, list[str]] = Field(default_factory=dict)
    clip_outliers: bool = False
    remove_outliers: bool = False
    variance_threshold: float = Field(0, ge=0)
    select_k: int | None = Field(None, ge=1)


class MetricConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    metric: Literal["accuracy", "balanced_accuracy", "f1_macro", "minority_recall", "roc_auc", "pr_auc_average_precision", "mae", "rmse", "r2", "silhouette"]
    operator: Literal["min", "max"]
    value: float


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Path
    problem_type: ProblemType | None = None
    target: str | None = None
    models: list[str] = Field(default_factory=list, max_length=8)
    cluster_count: int = Field(3, ge=2, le=30)
    optimize: bool = False
    evaluation_policy: Literal["performance", "validation", "correction"] = "correction"
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)
    limits: Limits = Field(default_factory=Limits)
    acceptance: list[MetricConstraint] = Field(default_factory=list, max_length=12)
    parameters: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)


class Detection(BaseModel):
    problem_type: ProblemType | Literal["unknown"]
    clarification_required: bool
    reason: str


class Validation(BaseModel):
    valid: bool
    detection: Detection
    errors: list[str]
    warnings: list[str]
    recommendations: list[str]
