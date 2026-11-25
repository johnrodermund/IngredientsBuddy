"""Types and protocols for the ingredient LLM, plus the Claude API implementation."""

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any, Literal, Protocol

import anthropic
from pydantic import BaseModel, Field, ValidationError

from ingredientsbuddy.config import Settings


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
    cache_creation_tokens: int = 0


class LLMUnavailable(Exception):
    """The LLM could not be reached or refused to answer (throttled, erroring, outage)."""


class IngredientLLM(Protocol):
    def research(self, name: str, context: str) -> tuple[IngredientDraft | None, Usage]: ...

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]: ...


class Budget(Protocol):
    def can_spend(self) -> bool: ...

    def record(self, usage: Usage) -> float: ...


_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_SAME_SCHEMA = {
    "type": "object",
    "properties": {"same": {"type": "boolean"}},
    "required": ["same"],
    "additionalProperties": False,
}


def _research_prompt() -> str:
    return resources.files("ingredientsbuddy").joinpath("prompts/research_system.md").read_text("utf-8")


def _usage(requested: str, response: Any, settings: Settings) -> Usage:
    """Usage as billed. A fallback model's own rates apply when response.model is a priced model."""
    served = getattr(response, "model", None)
    usage = response.usage
    return Usage(
        model_id=served if served in settings.prices_per_mtok else requested,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
    )


def _text(response: Any) -> str:
    return next((blk.text for blk in response.content if blk.type == "text"), "")


class ClaudeIngredientLLM:
    """IngredientLLM backed by the Claude API. Bedrock later means a sibling class, nothing else."""

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self.settings = settings
        self.client = client or anthropic.Anthropic(
            timeout=settings.llm_timeout_s, max_retries=settings.llm_max_retries
        )
        self._system = _research_prompt()
        self._draft_format = {"type": "json_schema", "schema": anthropic.transform_schema(IngredientDraft)}

    def research(self, name: str, context: str) -> tuple[IngredientDraft | None, Usage]:
        """Returns (None, usage) on refusal, truncation or invalid output; usage is always the billed usage."""
        model = self.settings.sonnet_model_id
        content = f"Ingredient name: {name}"
        if context:
            content += f"\nContext: {context}"
        try:
            response = self.client.beta.messages.create(
                model=model,
                max_tokens=8000,
                system=self._system,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": "medium", "format": self._draft_format},
                cache_control={"type": "ephemeral"},
                betas=[_FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.RateLimitError as e:
            raise LLMUnavailable("Claude API rate limited") from e
        except anthropic.APIStatusError as e:
            raise LLMUnavailable(f"Claude API error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise LLMUnavailable("Claude API unreachable") from e
        except anthropic.APIError as e:
            raise LLMUnavailable("Claude API error") from e
        usage = _usage(model, response, self.settings)
        if response.stop_reason in ("refusal", "max_tokens"):
            return None, usage
        try:
            return IngredientDraft.model_validate_json(_text(response)), usage
        except ValidationError:
            return None, usage

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        model = self.settings.haiku_model_id
        prompt = (
            "Do these two US food-label ingredient names refer to the same ingredient "
            f"(same substance, just a synonym or spelling variant)?\n1. {a}\n2. {b}"
        )
        try:
            response = self.client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SAME_SCHEMA}},
            )
        except anthropic.RateLimitError as e:
            raise LLMUnavailable("Claude API rate limited") from e
        except anthropic.APIStatusError as e:
            raise LLMUnavailable(f"Claude API error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise LLMUnavailable("Claude API unreachable") from e
        except anthropic.APIError as e:
            raise LLMUnavailable("Claude API error") from e
        usage = _usage(model, response, self.settings)
        if response.stop_reason == "refusal":
            return False, usage
        try:
            return bool(json.loads(_text(response))["same"]), usage
        except (ValueError, KeyError, TypeError):
            return False, usage
