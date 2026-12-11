"""Define bounded request, metadata and DSPM feature contracts for ADAML."""
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ..schemas.project import ProblemType

ProviderName = Literal["openml", "kaggle", "local", "synthetic"]


class Requirements(BaseModel):
    model_config = ConfigDict(extra="forbid")
    problem_statement: str = Field("", max_length=1000)
    problem_type: ProblemType | None = None
    domain: str = Field("", max_length=100)
    target: str | None = Field(None, max_length=200)
    expected_features: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=30)
    characteristics: str = Field("", max_length=300)
    preferred_rows: int | None = Field(None, ge=12)
    geography: str = Field("", max_length=100)


class SearchRequest(Requirements):
    query_hints: list[Annotated[str, Field(max_length=80)]] = Field(default_factory=list, max_length=5)
    refresh: bool = False
    limit: int = Field(10, ge=1, le=10)


class Metadata(BaseModel):
    dataset_id: str
    provider: ProviderName
    name: str
    description: str | None = None
    source_url: str | None = None
    license: str | None = None
    file_format: str | None = None
    row_count: int | None = Field(None, ge=0)
    column_count: int | None = Field(None, ge=0)
    file_size_bytes: int | None = Field(None, ge=0)
    target_column: str | None = None
    feature_names: list[str] = Field(default_factory=list)
    numerical_feature_count: int | None = Field(None, ge=0)
    categorical_feature_count: int | None = Field(None, ge=0)
    missing_value_percentage: float | None = Field(None, ge=0, le=100)
    duplicate_percentage: float | None = Field(None, ge=0, le=100)
    class_count: int | None = Field(None, ge=0)
    class_distribution: dict[str, int] | None = None
    supported_problem_types: list[ProblemType] = Field(default_factory=list)
    domain: str | None = None
    download_available: bool | None = None
    metadata_provenance: dict[str, str] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)


class Compatibility(BaseModel):
    status: Literal["compatible", "potentially_compatible", "incompatible", "insufficient_information"]
    reasons: list[str]
    matches: list[str]
    missing: list[str]


class FeatureVector(BaseModel):
    version: Literal["1.0"] = "1.0"
    names: list[str]
    values: list[float | int | None]
    missing: list[bool]
    provenance: list[str | None]


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class Candidate(BaseModel):
    id: UUID
    metadata: Metadata
    compatibility: Compatibility
    features: FeatureVector
    equivalents: list[Metadata] = Field(default_factory=list)


class Selection(BaseModel):
    search_id: UUID
    license_reviewed: bool = False


class Download(BaseModel):
    search_id: UUID
    member: str | None = Field(None, max_length=512)


class Confirmation(BaseModel):
    requirements: Requirements = Field(default_factory=Requirements)
    approved: bool = False


class Synthetic(BaseModel):
    problem_type: ProblemType
    approved: bool = False
    samples: int = Field(150, ge=30, le=10000)
    features: int = Field(5, ge=2, le=50)
    random_seed: int = Field(42, ge=0, le=2**32-1)
    noise: float = Field(0.1, ge=0, le=10)
    missing_ratio: float = Field(0, ge=0, le=0.25)
    minority_weight: float | None = Field(None, ge=0.1, le=0.5)
