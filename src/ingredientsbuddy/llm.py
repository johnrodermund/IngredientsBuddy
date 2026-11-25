"""Types and protocols for the ingredient LLM. The Claude implementation arrives in Task 6."""

from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field


class Reference(BaseModel):
    title: str
    url: str


class IngredientDraft(BaseModel):
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    step: int = Field(ge=1, le=5)
    step_reason: str
    default_role: Literal["functional", "cosmetic"]
    source_materials: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    source_unclear: bool = False
    description: str
    references: list[Reference] = Field(default_factory=list)


@dataclass(frozen=True)
class Usage:
    model_id: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0


class LLMUnavailable(Exception):
    """The LLM could not be reached or refused to answer (throttled, erroring, outage)."""


class IngredientLLM(Protocol):
    def research(self, name: str, context: str) -> tuple[IngredientDraft | None, Usage]: ...

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]: ...


class Budget(Protocol):
    def can_spend(self) -> bool: ...

    def record(self, usage: Usage) -> float: ...
