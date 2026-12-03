"""Declare the typed async interface and stable trace names for specialized agents."""
from enum import StrEnum
from typing import Protocol, TypeVar

from pydantic import BaseModel

from ..schemas.contracts import AgentContext

Input = TypeVar("Input", bound=BaseModel, contravariant=True)
Output = TypeVar("Output", bound=BaseModel, covariant=True)


class AgentName(StrEnum):
    REQUIREMENTS = "requirements"
    RESOURCES = "resource_analysis"
    DATASET = "dataset"
    ENGINEERING = "data_engineering"
    SELECTION = "model_selection"
    TRAINING = "training"
    EVALUATION = "evaluation"
    DEVELOPMENT = "development"


class Agent(Protocol[Input, Output]):
    @property
    def name(self) -> AgentName: ...

    async def execute(self, payload: Input, context: AgentContext) -> Output: ...
