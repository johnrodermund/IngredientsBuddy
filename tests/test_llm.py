from types import SimpleNamespace

import anthropic
import httpx
import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, make_draft

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import (
    ClaudeIngredientLLM,
    IngredientDraft,
    LLMUnavailable,
    Reference,
    Usage,
)

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


def _usage(i=11, o=22, cr=5):
    return SimpleNamespace(input_tokens=i, output_tokens=o, cache_read_input_tokens=cr)


class StubClient:
    """Stands in for anthropic.Anthropic: records calls, returns or raises canned results."""

    def __init__(self, parse_result=None, create_result=None, error=None):
        self.calls = {}
        self._parse, self._create, self._error = parse_result, create_result, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._do_parse))
        self.messages = SimpleNamespace(create=self._do_create)

    def _do_parse(self, **kw):
        self.calls["parse"] = kw
        if self._error:
            raise self._error
        return self._parse

    def _do_create(self, **kw):
        self.calls["create"] = kw
        if self._error:
            raise self._error
        return self._create


def _llm(client):
    return ClaudeIngredientLLM(get_settings(), client=client)


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx.Response(code, request=req), body=None)


def test_research_returns_draft_and_usage():
    draft = make_draft("maltodextrin")
    client = StubClient(
        parse_result=SimpleNamespace(stop_reason="end_turn", parsed_output=draft, usage=_usage())
    )
    got, usage = _llm(client).research("maltodextrin", "in: candy")
    assert got == draft
    assert usage == Usage(SONNET, 11, 22, 5)
    kw = client.calls["parse"]
    assert kw["model"] == SONNET
    assert kw["max_tokens"] == 8000
    assert kw["output_format"] is IngredientDraft
    assert kw["output_config"] == {"effort": "medium"}
    assert kw["cache_control"] == {"type": "ephemeral"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert "never invent a url" in kw["system"].lower()
    assert "maltodextrin" in kw["messages"][0]["content"]
    assert "candy" in kw["messages"][0]["content"]


def test_research_refusal_returns_none_without_reading_content():
    class Refused:
        stop_reason = "refusal"
        usage = _usage(3, 0, 0)

        @property
        def parsed_output(self):
            raise AssertionError("content read despite refusal")

    draft, usage = _llm(StubClient(parse_result=Refused())).research("x", "")
    assert draft is None
    assert usage == Usage(SONNET, 3, 0, 0)


def test_research_unparseable_output_returns_none():
    res = SimpleNamespace(stop_reason="end_turn", parsed_output=None, usage=_usage())
    assert _llm(StubClient(parse_result=res)).research("x", "")[0] is None


def test_same_ingredient_true_and_request_shape():
    res = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text='{"same": true}')],
        usage=_usage(),
    )
    client = StubClient(create_result=res)
    same, usage = _llm(client).same_ingredient("vitamin c", "ascorbic acid")
    assert same is True
    assert usage.model_id == HAIKU
    kw = client.calls["create"]
    assert kw["model"] == HAIKU and kw["max_tokens"] == 1024
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["schema"]["required"] == ["same"]


def test_same_ingredient_refusal_is_false():
    res = SimpleNamespace(stop_reason="refusal", content=[], usage=_usage())
    assert _llm(StubClient(create_result=res)).same_ingredient("a", "b")[0] is False


def test_same_ingredient_bad_json_is_false():
    res = SimpleNamespace(
        stop_reason="end_turn", content=[SimpleNamespace(type="text", text="nope")], usage=_usage()
    )
    assert _llm(StubClient(create_result=res)).same_ingredient("a", "b")[0] is False


@pytest.mark.parametrize(
    "error",
    [
        _status_error(anthropic.RateLimitError, 429),
        _status_error(anthropic.InternalServerError, 500),
        anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")),
    ],
)
def test_api_errors_become_llm_unavailable(error):
    llm = _llm(StubClient(error=error))
    with pytest.raises(LLMUnavailable):
        llm.research("x", "")
    with pytest.raises(LLMUnavailable):
        llm.same_ingredient("a", "b")


def test_kb_treats_unavailable_as_pending(session):
    kb = KnowledgeBase(session, FakeEmbedder(), FakeLLM(unavailable=True), FakeBudget(), get_settings())
    assert kb.resolve("brand new thing", "").how == "pending"


def test_kb_verifier_filters_references(session):
    draft = make_draft("thing").model_copy(
        update={
            "references": [Reference(title="a", url="https://a"), Reference(title="b", url="https://b")]
        }
    )
    kb = KnowledgeBase(
        session,
        FakeEmbedder(),
        FakeLLM({"thing": draft}),
        FakeBudget(),
        get_settings(),
        verifier=lambda refs: [r for r in refs if r.url == "https://b"],
    )
    info = kb.resolve("thing", "").info
    assert [r["url"] for r in info.references] == ["https://b"]
