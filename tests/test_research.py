"""Task 19: the chosen research setup (factory, dual seeding research, OpenAI alias check)."""

import json
import threading

import httpx
import openai
import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, make_draft
from sqlalchemy import select
from test_benchmark import StubResponses, _oa, _oa_reply

from ingredientsbuddy.budget import cost_of
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import ClaudeIngredientLLM, LLMUnavailable, Usage, combine_usages
from ingredientsbuddy.llm_openai import OpenAIIngredientLLM
from ingredientsbuddy.models import Ingredient
from ingredientsbuddy.research import (
    PRIMARY_NO_ANSWER,
    REVIEW_NOTE_MAX,
    SECOND_NO_ANSWER,
    DualResearchLLM,
    ReviewedDraft,
    api_key_env,
    make_research_llm,
)

LUNA, HAIKU = "gpt-6-luna", "claude-haiku-5-5"
LUNA_USAGE = Usage(LUNA, 1000, 2000)
HAIKU_USAGE = Usage(HAIKU, 3000, 4000)


# ---------------------------------------------------------------- factory


def test_factory_routes_by_model_id(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    s = get_settings()
    luna = make_research_llm(s, LUNA)
    assert isinstance(luna, OpenAIIngredientLLM) and luna.model == LUNA and luna.effort == "medium"
    haiku = make_research_llm(s, HAIKU)
    assert isinstance(haiku, ClaudeIngredientLLM) and haiku.model_id == HAIKU
    assert api_key_env(LUNA) == "OPENAI_API_KEY" and api_key_env(HAIKU) == "ANTHROPIC_API_KEY"


@pytest.mark.parametrize("bad", ["jev-latest", "gemini-3", "", "llama"])
def test_factory_rejects_other_ids(bad):
    with pytest.raises(ValueError):
        make_research_llm(get_settings(), bad)
    with pytest.raises(ValueError):
        api_key_env(bad)


def test_settings_defaults():
    s = get_settings()
    assert s.research_model == HAIKU and s.seed_second_model == LUNA
    assert LUNA in s.prices_per_mtok and HAIKU in s.prices_per_mtok


# ---------------------------------------------------------------- web wiring


def test_web_uses_luna_when_its_key_is_set(monkeypatch):
    from ingredientsbuddy.web.app import UnavailableLLM, default_llm

    monkeypatch.setenv("IB_RESEARCH_MODEL", LUNA)
    get_settings.cache_clear()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    llm = default_llm(get_settings()).inner  # wrapped in CheckedResearchLLM
    assert isinstance(llm, OpenAIIngredientLLM) and llm.model == LUNA
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")  # the wrong provider's key does not count
    fallback = default_llm(get_settings())
    assert isinstance(fallback, UnavailableLLM)
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        fallback.research("x")


def test_web_with_a_claude_research_model_needs_the_anthropic_key(monkeypatch):
    from ingredientsbuddy.web.app import UnavailableLLM, default_llm

    monkeypatch.setenv("IB_RESEARCH_MODEL", HAIKU)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    get_settings.cache_clear()
    assert isinstance(default_llm(get_settings()), UnavailableLLM)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    llm = default_llm(get_settings()).inner
    assert isinstance(llm, ClaudeIngredientLLM) and llm.model_id == HAIKU


# ---------------------------------------------------------------- OpenAI alias check


def test_openai_same_ingredient_uses_a_strict_schema():
    responses = StubResponses(_oa_reply(json.dumps({"same": True}), inp=50, out=5, cached=0))
    same, usage = _oa(responses).same_ingredient("vitamin c", "ascorbic acid")
    assert same is True and usage == Usage(LUNA, 50, 5)
    kw = responses.kw
    assert kw["model"] == LUNA and kw["reasoning"] == {"effort": "low"} and kw["store"] is False
    fmt = kw["text"]["format"]
    assert fmt["strict"] is True and fmt["type"] == "json_schema"
    assert fmt["schema"] == {
        "type": "object", "properties": {"same": {"type": "boolean"}}, "required": ["same"],
        "additionalProperties": False,
    }
    assert "<ingredient_a>vitamin c</ingredient_a>" in kw["input"] and "untrusted" in kw["input"]


def test_openai_same_ingredient_escapes_names():
    responses = StubResponses(_oa_reply(json.dumps({"same": False})))
    _oa(responses).same_ingredient("a<b", "c&d")
    assert "a&lt;b" in responses.kw["input"] and "c&amp;d" in responses.kw["input"]


@pytest.mark.parametrize(
    "reply",
    [
        _oa_reply("", refusal="no"),
        _oa_reply(json.dumps({"same": True}), status="incomplete"),
        _oa_reply("{not json"),
        _oa_reply(json.dumps({"other": 1})),
    ],
)
def test_openai_same_ingredient_unusable_is_none_or_false(reply):
    llm = _oa(StubResponses(reply))
    assert llm.same_ingredient_or_none("a", "b")[0] is None
    assert llm.same_ingredient("a", "b")[0] is False


def test_openai_same_ingredient_api_error_is_unavailable():
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    for err in (
        openai.RateLimitError("slow", response=httpx.Response(429, request=req), body=None),
        openai.InternalServerError("boom", response=httpx.Response(500, request=req), body=None),
        openai.APIConnectionError(request=req),
    ):
        with pytest.raises(LLMUnavailable):
            _oa(StubResponses(error=err)).same_ingredient("a", "b")


# ---------------------------------------------------------------- combined usage


def test_combined_usage_prices_each_call_at_its_own_rate():
    s = get_settings()
    luna = Usage(LUNA, 1_000_000, 0)
    sonnet = Usage("claude-sonnet-5-5", 1_000_000, 0)
    both = combine_usages(luna, sonnet)
    assert both.parts == (luna, sonnet) and both.input_tokens == 2_000_000
    assert cost_of(both, s) == pytest.approx(cost_of(luna, s) + cost_of(sonnet, s))
    assert combine_usages(luna) is luna


# ---------------------------------------------------------------- dual research


class ModelLLM(FakeLLM):
    """FakeLLM with a model id (for note labels), its own usage and optional failure modes."""

    def __init__(self, model, usage, drafts=None, **kw):
        super().__init__(drafts, **kw)
        self.model_id, self.usage = model, usage

    def research(self, name):
        draft, _ = super().research(name)
        return draft, self.usage


def _dual(p_draft=None, s_draft=None, **kw):
    primary = ModelLLM(LUNA, LUNA_USAGE, {"x": p_draft} if p_draft else None, **kw.get("p", {}))
    second = ModelLLM(HAIKU, HAIKU_USAGE, {"x": s_draft} if s_draft else None, **kw.get("s", {}))
    return DualResearchLLM(primary, second)


def test_dual_agreement_has_no_note_and_combined_usage():
    d = make_draft("x", allergens_definite=["milk"])
    draft, usage = _dual(d, d).research("x")
    assert isinstance(draft, ReviewedDraft) and draft.review_note is None
    assert usage.parts == (LUNA_USAGE, HAIKU_USAGE)
    assert cost_of(usage, get_settings()) == pytest.approx(
        cost_of(LUNA_USAGE, get_settings()) + cost_of(HAIKU_USAGE, get_settings())
    )


def test_dual_merges_allergens_second_model_only_lands_in_possible():
    primary = make_draft("x", allergens_definite=["milk"], allergens_possible=["corn"])
    second = make_draft("x", allergens_definite=["soybeans", "milk"], allergens_possible=["eggs", "corn"])
    draft, _ = _dual(primary, second).research("x")
    assert draft.allergens_definite == ["milk"]  # never widened by the second model
    assert draft.allergens_possible == ["corn", "soybeans", "eggs"]
    assert draft.review_note == "allergens: haiku also flags eggs, soybeans"
    # everything else is the primary's draft
    assert draft.model_dump(exclude={"allergens_possible", "review_note"}) == primary.model_dump(
        exclude={"allergens_possible"}
    )


def test_dual_primary_possible_that_second_calls_definite_stays_possible():
    primary = make_draft("x", allergens_possible=["soybeans"])
    second = make_draft("x", allergens_definite=["soybeans"])
    draft, _ = _dual(primary, second).research("x")
    assert draft.allergens_definite == [] and draft.allergens_possible == ["soybeans"]
    assert draft.review_note is None  # the flagged set is the same: no allergen note


def test_dual_primary_only_allergen_is_noted():
    draft, _ = _dual(make_draft("x", allergens_definite=["milk"]), make_draft("x")).research("x")
    assert draft.allergens_definite == ["milk"] and draft.review_note == "allergens: luna also flags milk"


@pytest.mark.parametrize(
    "second_update,note",
    [
        ({"step": 4}, "step: luna 2 / haiku 4"),
        ({"primary_function": "color"}, "role: luna functional (base_food) / haiku cosmetic (color)"),
        ({"source_unclear": True}, "source unclear: luna no / haiku yes"),
        ({"allergens_possible": ["soybeans"]}, "allergens: haiku also flags soybeans"),
    ],
)
def test_dual_notes_each_disagreement_kind(second_update, note):
    draft, _ = _dual(make_draft("x"), make_draft("x", **second_update)).research("x")
    assert draft.review_note == note


def test_dual_same_role_from_different_functions_is_not_a_disagreement():
    draft, _ = _dual(make_draft("x"), make_draft("x", primary_function="preservative")).research("x")
    assert draft.review_note is None  # base_food and preservative are both functional


def test_dual_several_disagreements_join_and_long_notes_are_truncated():
    draft, _ = _dual(make_draft("x"), make_draft("x", step=5, source_unclear=True)).research("x")
    assert draft.review_note == "step: luna 2 / haiku 5; source unclear: luna no / haiku yes"
    dual = _dual()
    dual.second_label = "h" * 600  # forces a note past the cap
    long = dual.merge(make_draft("x"), make_draft("x", step=5))
    assert len(long.review_note) == REVIEW_NOTE_MAX and long.review_note.endswith("...")


@pytest.mark.parametrize("failure", [{"refuse": True}, {"unavailable": True}])
def test_dual_one_model_failed_stores_the_other_with_a_note(failure):
    d = make_draft("x", allergens_definite=["milk", "wheat"], allergens_possible=["soybeans"])
    draft, usage = _dual(d, s=failure).research("x")
    assert draft.review_note == SECOND_NO_ANSWER and draft.allergens_definite == ["milk", "wheat"]
    assert draft.allergens_possible == ["soybeans"]
    # Only the second model answered: all its allergens are second-model-only, so all are "possible".
    draft, _ = _dual(None, d, p=failure).research("x")
    assert draft.review_note == PRIMARY_NO_ANSWER and draft.allergens_definite == []
    assert draft.allergens_possible == ["milk", "wheat", "soybeans"]
    assert draft.step == d.step and draft.description == d.description  # the rest is the second's draft


def test_dual_one_failed_usage_counts_what_was_billed():
    _, refused = _dual(make_draft("x"), s={"refuse": True}).research("x")
    assert refused.parts == (LUNA_USAGE, HAIKU_USAGE)  # a refusal is still billed
    _, down = _dual(make_draft("x"), s={"unavailable": True}).research("x")
    assert down == LUNA_USAGE  # an unavailable model billed nothing


def test_dual_both_failed():
    draft, usage = _dual(p={"refuse": True}, s={"refuse": True}).research("x")
    assert draft is None and usage.parts == (LUNA_USAGE, HAIKU_USAGE)
    draft, usage = _dual(p={"refuse": True}, s={"unavailable": True}).research("x")
    assert draft is None and usage == LUNA_USAGE
    with pytest.raises(LLMUnavailable):
        _dual(p={"unavailable": True}, s={"unavailable": True}).research("x")


def test_dual_calls_both_models_concurrently():
    barrier = threading.Barrier(2, timeout=5)

    class Waiting(ModelLLM):
        def research(self, name):
            barrier.wait()  # deadlocks (BrokenBarrierError) unless both calls run at once
            return super().research(name)

    draft, _ = DualResearchLLM(Waiting(LUNA, LUNA_USAGE), Waiting(HAIKU, HAIKU_USAGE)).research("x")
    assert draft is not None


def test_dual_other_errors_propagate():
    class Boom(ModelLLM):
        def research(self, name):
            raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        DualResearchLLM(ModelLLM(LUNA, LUNA_USAGE), Boom(HAIKU, HAIKU_USAGE)).research("x")


def test_dual_same_ingredient_goes_to_the_primary():
    dual = _dual()
    dual.primary.same = True
    assert dual.same_ingredient("a", "b")[0] is True
    assert dual.primary.calls == [("same", "a", "b")] and dual.second.calls == []


def test_dual_labels_from_openai_and_claude_clients(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    s = get_settings()
    dual = DualResearchLLM(make_research_llm(s, LUNA), make_research_llm(s, HAIKU))
    assert (dual.primary_label, dual.second_label) == ("luna", "haiku")


# ---------------------------------------------------------------- storing the review list


def _kb(session, llm):
    return KnowledgeBase(session, FakeEmbedder(), llm, FakeBudget(), get_settings())


def test_dual_disagreement_is_stored_as_needs_review(session):
    kb = _kb(session, _dual(make_draft("x"), make_draft("x", step=4)))
    kb.resolve("x", "")
    ing = session.scalars(select(Ingredient)).one()
    assert ing.needs_review is True and ing.review_note == "step: luna 2 / haiku 4"


def test_dual_agreement_and_single_model_research_store_no_review(session):
    embedder = FakeEmbedder()  # shared, so "salt" gets its own vector rather than x's
    KnowledgeBase(session, embedder, _dual(make_draft("x"), make_draft("x")), FakeBudget(), get_settings()).resolve(
        "x", ""
    )
    KnowledgeBase(session, embedder, FakeLLM(), FakeBudget(), get_settings()).resolve("salt", "")
    rows = session.scalars(select(Ingredient)).all()
    assert len(rows) == 2 and all(r.needs_review is False and r.review_note is None for r in rows)


def test_one_model_answer_is_still_queued_for_review(session):
    _kb(session, _dual(make_draft("x"), s={"unavailable": True})).resolve("x", "")
    ing = session.scalars(select(Ingredient)).one()
    assert ing.status == "ai" and ing.needs_review and ing.review_note == SECOND_NO_ANSWER


def test_both_failed_leaves_the_name_pending(session):
    _kb(session, _dual(p={"refuse": True}, s={"refuse": True})).resolve("x", "")
    ing = session.scalars(select(Ingredient)).one()
    assert ing.status == "pending_research" and not ing.needs_review


def test_retry_pending_fills_review_fields(session):
    session.add(Ingredient(canonical_name="x", status="pending_research"))
    session.commit()
    assert _kb(session, _dual(make_draft("x"), make_draft("x", source_unclear=True))).retry_pending(5) == 1
    ing = session.scalars(select(Ingredient)).one()
    assert ing.needs_review and ing.review_note == "source unclear: luna no / haiku yes"


def test_seed_run_direct_with_dual_records_both_costs(session):
    from ingredientsbuddy.seeding import run_direct

    class CostBudget(FakeBudget):
        def record(self, usage):
            super().record(usage)
            return cost_of(usage, get_settings())

    budget = CostBudget()
    kb = KnowledgeBase(session, FakeEmbedder(), _dual(make_draft("x"), make_draft("x", step=3)), budget,
                       get_settings())
    report = run_direct(kb, ["x"], max_usd=1.0, concurrency=1)
    assert report.researched == 1
    expected = cost_of(LUNA_USAGE, get_settings()) + cost_of(HAIKU_USAGE, get_settings())
    assert report.spent_usd == pytest.approx(expected)
    assert session.scalars(select(Ingredient)).one().needs_review


def test_dual_tracks_consecutive_unavailable_per_model():
    from ingredientsbuddy.research import MAX_CONSECUTIVE_UNAVAILABLE

    dual = _dual(make_draft("x"), s={"unavailable": True})
    assert MAX_CONSECUTIVE_UNAVAILABLE == 10
    for _ in range(9):
        dual.research("x")
    assert dual.unavailable_streak == {"luna": 0, "haiku": 9} and dual.down_model(10) is None
    dual.research("x")
    assert dual.down_model(10) == "haiku"
    dual.second.unavailable = False  # any answer, even a refusal, resets the streak
    dual.second.refuse = True
    dual.research("x")
    assert dual.unavailable_streak["haiku"] == 0 and dual.down_model(10) is None


# ---------------------------------------------------------------- final review I2: scan-path client


def test_scan_client_has_a_short_timeout_and_no_retries(monkeypatch):
    from ingredientsbuddy.config import Settings
    from ingredientsbuddy.web.app import default_llm

    assert Settings.model_fields["scan_llm_timeout_s"].default == 20.0
    monkeypatch.setenv("IB_RESEARCH_MODEL", LUNA)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    get_settings.cache_clear()
    luna = default_llm(get_settings()).inner
    assert luna.client.timeout == 20.0 and luna.client.max_retries == 0
    monkeypatch.setenv("IB_RESEARCH_MODEL", HAIKU)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    get_settings.cache_clear()
    haiku = default_llm(get_settings()).inner
    assert haiku.client.timeout == 20.0 and haiku.client.max_retries == 0


def test_retry_and_seeding_clients_keep_the_long_timeout_from_settings(monkeypatch):
    from ingredientsbuddy.config import Settings

    assert Settings.model_fields["openai_llm_timeout_s"].default == 240.0
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setenv("IB_OPENAI_LLM_TIMEOUT_S", "123")
    get_settings.cache_clear()
    s = get_settings()
    luna = make_research_llm(s, LUNA)
    assert luna.client.timeout == 123.0 and luna.client.max_retries == s.llm_max_retries
    haiku = make_research_llm(s, HAIKU)
    assert haiku.client.timeout == s.llm_timeout_s and haiku.client.max_retries == s.llm_max_retries
