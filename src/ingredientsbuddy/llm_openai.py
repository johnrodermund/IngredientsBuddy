"""IngredientLLM research backed by the OpenAI Responses API (used only by `ib benchmark`).

Same system prompt and same framed user content as Claude: the request is shaped by the
shared `build_research_request`, and only the transport differs.
"""

from typing import Any

import openai
from pydantic import BaseModel, ValidationError

from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import (
    RESEARCH_MAX_TOKENS,
    IngredientDraft,
    LLMUnavailable,
    Usage,
    _research_prompt,
    build_research_request,
)

# Room for reasoning tokens (billed as output) as well as the answer: the shared research cap.
MAX_OUTPUT_TOKENS = RESEARCH_MAX_TOKENS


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
    ) -> None:
        self.model = model
        self.effort = effort
        self.settings = settings
        self.client = client or openai.OpenAI(  # reads OPENAI_API_KEY
            timeout=settings.llm_timeout_s * 4, max_retries=settings.llm_max_retries
        )
        self.draft_type = draft_type
        self.system = system if system is not None else _research_prompt()
        self.schema = draft_strict_schema(draft_type)

    def research(self, name: str) -> tuple[Any, Usage]:
        """Returns (None, usage) on refusal, truncation or invalid output; usage is always the billed usage."""
        draft, usage, _ = self.research_raw(name)
        return draft, usage

    def research_raw(self, name: str) -> tuple[Any, Usage, str | None]:
        """research() plus the raw response text (None when there was none), for the benchmark log."""
        shared = build_research_request(self.settings, self.system, name, {}, self.model)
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
        except openai.RateLimitError as e:
            raise LLMUnavailable("OpenAI API rate limited") from e
        except openai.APIStatusError as e:
            raise LLMUnavailable(f"OpenAI API error {e.status_code}") from e
        except openai.APIConnectionError as e:
            raise LLMUnavailable("OpenAI API unreachable") from e
        except openai.APIError as e:
            raise LLMUnavailable("OpenAI API error") from e
        usage = _usage(self.model, response)
        raw = response.output_text or None
        if response.status == "incomplete" or _refused(response):
            return None, usage, raw
        try:
            return self.draft_type.model_validate_json(raw or ""), usage, raw
        except ValidationError:
            return None, usage, raw
