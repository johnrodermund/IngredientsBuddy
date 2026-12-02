"""IngredientLLM backed by the OpenAI Responses API (the site's research model, and `ib benchmark`).

Same system prompt and same framed user content as Claude: the request is shaped by the
shared `build_research_request`, and only the transport differs.
"""

import json
from typing import Any

import openai
from pydantic import BaseModel, ValidationError

from ingredientsbuddy import tracing
from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import (
    _SAME_SCHEMA,
    RESEARCH_MAX_TOKENS,
    IngredientDraft,
    LLMUnavailable,
    Usage,
    _research_prompt,
    build_research_request,
    same_ingredient_prompt,
)

# Room for reasoning tokens (billed as output) as well as the answer: the shared research cap.
MAX_OUTPUT_TOKENS = RESEARCH_MAX_TOKENS
# The alias check is a one-word answer after low-effort reasoning (Claude's check uses 1024).
SAME_MAX_OUTPUT_TOKENS = 1024


def draft_strict_schema(draft_type: type[BaseModel] = IngredientDraft) -> dict[str, Any]:
    """A draft model in OpenAI strict form (every field required, no extra properties, defaults dropped).

    Anthropic's `transform_schema` output is not reused: OpenAI's strict mode wants its own
    normalisation, which the SDK exposes publicly as `openai.pydantic_function_tool`.
    """
    return _without_defaults(openai.pydantic_function_tool(draft_type)["function"]["parameters"])


def _without_defaults(node: Any) -> Any:
    """Drop every "default" keyword (the helper keeps them; every field is required in strict mode anyway)."""
    if isinstance(node, dict):
        return {k: _without_defaults(v) for k, v in node.items() if k != "default"}
    if isinstance(node, list):
        return [_without_defaults(v) for v in node]
    return node


def _usage(requested: str, response: Any) -> Usage:
    """Usage as billed. Cached input is split out (it bills at a tenth); reasoning tokens are already in output."""
    u = response.usage
    served = getattr(response, "model", None)
    served = served if isinstance(served, str) else None
    if u is None:
        return Usage(requested, 0, 0, served_model=served)
    cached = getattr(u.input_tokens_details, "cached_tokens", 0) or 0
    return Usage(requested, u.input_tokens - cached, u.output_tokens, cache_read_tokens=cached, served_model=served)


def _unavailable(e: openai.APIError) -> LLMUnavailable:
    if isinstance(e, openai.RateLimitError):
        return LLMUnavailable("OpenAI API rate limited")
    if isinstance(e, openai.APIStatusError):
        return LLMUnavailable(f"OpenAI API error {e.status_code}")
    if isinstance(e, openai.APIConnectionError):
        return LLMUnavailable("OpenAI API unreachable")
    return LLMUnavailable("OpenAI API error")


def _refused(response: Any) -> bool:
    return any(
        getattr(part, "type", None) == "refusal"
        for item in response.output
        if getattr(item, "type", None) == "message"
        for part in item.content
    )


class OpenAIIngredientLLM:
    def __init__(
        self,
        model: str,
        effort: str,
        settings: Settings,
        client: openai.OpenAI | None = None,
        draft_type: type[BaseModel] = IngredientDraft,
        system: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        # `timeout` / `max_retries` override the settings (the scan path's short, single-attempt client).
        self.model = model
        self.effort = effort
        self.settings = settings
        self.client = tracing.wrap_openai(  # unchanged unless LangSmith tracing is on
            client
            or openai.OpenAI(  # reads OPENAI_API_KEY
                timeout=settings.openai_llm_timeout_s if timeout is None else timeout,
                max_retries=settings.llm_max_retries if max_retries is None else max_retries,
            )
        )
        self.draft_type = draft_type
        self.system = system if system is not None else _research_prompt()
        self.schema = draft_strict_schema(draft_type)

    def research(self, name: str, feedback: str | None = None) -> tuple[Any, Usage]:
        """Returns (None, usage) on refusal, truncation or invalid output; usage is always the billed usage."""
        draft, usage, _ = self.research_raw(name, feedback)
        return draft, usage

    @tracing.traced(
        "research ingredient",
        inputs=lambda self, name, feedback=None: {"name": name, "model": self.model, "retry": feedback is not None},
    )
    def research_raw(self, name: str, feedback: str | None = None) -> tuple[Any, Usage, str | None]:
        """research() plus the raw response text (None when there was none), for the benchmark log."""
        shared = build_research_request(self.settings, self.system, name, {}, self.model, feedback)
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=shared["system"][0]["text"],
                input=shared["messages"][0]["content"],
                reasoning={"effort": self.effort},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "ingredient_draft",
                        "schema": self.schema,
                        "strict": True,
                    }
                },
            )
        except openai.APIError as e:
            raise _unavailable(e) from e
        usage = _usage(self.model, response)
        raw = response.output_text or None
        if response.status == "incomplete" or _refused(response):
            return None, usage, raw
        try:
            return self.draft_type.model_validate_json(raw or ""), usage, raw
        except ValidationError:
            return None, usage, raw

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        same, usage = self.same_ingredient_or_none(a, b)
        return bool(same), usage  # a refusal or unusable output reads as "different"

    @tracing.traced("same ingredient", inputs=lambda self, a, b: {"a": a, "b": b, "model": self.model})
    def same_ingredient_or_none(self, a: str, b: str) -> tuple[bool | None, Usage]:
        """Like same_ingredient, but None (not False) when the answer is a refusal, cut off or unusable.

        Same question as the Claude check, asked of this adapter's own model at low effort, with a
        strict {"same": boolean} schema. API errors raise LLMUnavailable, as research_raw does.
        """
        try:
            response = self.client.responses.create(
                model=self.model,
                input=same_ingredient_prompt(a, b),
                reasoning={"effort": "low"},
                max_output_tokens=SAME_MAX_OUTPUT_TOKENS,
                store=False,
                text={
                    "format": {"type": "json_schema", "name": "same_ingredient", "schema": _SAME_SCHEMA, "strict": True}
                },
            )
        except openai.APIError as e:
            raise _unavailable(e) from e
        usage = _usage(self.model, response)
        if response.status == "incomplete" or _refused(response):
            return None, usage
        try:
            return bool(json.loads(response.output_text or "")["same"]), usage
        except (ValueError, KeyError, TypeError):
            return None, usage
