"""CheckedResearchLLM: research checked in code, retried once with the failures (paired comparison)."""

import pytest
from fakes import make_draft

from ingredientsbuddy import tracing
from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import LLMUnavailable, Usage, build_research_request
from ingredientsbuddy.research import CheckedResearchLLM, ReviewedDraft, production_research_llm

GOOD = make_draft("wheat flour", source_materials=["wheat"], allergens_definite=["wheat", "gluten"])
NO_GLUTEN = make_draft("wheat flour", source_materials=["wheat"], allergens_definite=["wheat"])
STILL_BAD = make_draft("flour", source_materials=["wheat"], allergens_definite=["wheat", "gluten"])


def usage(n=1):
    return Usage(model_id="claude-haiku-5-5", input_tokens=100 * n, output_tokens=10 * n)


class ScriptedLLM:
    """Answers in order; an exception in the script is raised. Records each call's feedback."""

    model_id = "claude-haiku-5-5"
    system = "the research prompt"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.feedback = []

    def research(self, name, feedback=None):
        self.feedback.append(feedback)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer, usage()

    def same_ingredient(self, a, b):
        return True, usage()


def settings(**kw):
    return Settings(database_url="postgresql://x", admin_password="x", off_user_agent="x", site_url="http://x", **kw)


def checked(*answers, mode="retry"):
    inner = ScriptedLLM(*answers)
    return CheckedResearchLLM(inner, settings(), mode=mode), inner


def test_a_passing_draft_is_published_after_one_call():
    llm, inner = checked(GOOD)
    draft, used = llm.research("wheat flour")
    assert draft == GOOD and not getattr(draft, "review_note", None)
    assert inner.feedback == [None] and used == usage()


def test_a_failure_is_retried_once_with_the_messages_and_the_previous_answer():
    llm, inner = checked(NO_GLUTEN, GOOD)
    draft, used = llm.research("wheat flour")
    assert draft.model_dump() == GOOD.model_dump() and not getattr(draft, "review_note", None)
    assert inner.feedback[0] is None
    assert "Wheat always brings gluten" in inner.feedback[1]
    assert '"allergens_definite":["wheat"]' in inner.feedback[1].replace(" ", "")
    assert used.input_tokens == 200 and len(used.parts) == 2  # both calls billed


def test_a_retry_that_still_fails_goes_to_the_review_list():
    llm, _ = checked(NO_GLUTEN, STILL_BAD)
    draft, _ = llm.research("wheat flour")
    assert isinstance(draft, ReviewedDraft) and draft.canonical_name == "flour"
    assert draft.review_note.startswith("checks failed after a retry: keeps_source_words")


def test_an_unavailable_retry_keeps_the_first_draft_for_review():
    llm, _ = checked(NO_GLUTEN, LLMUnavailable("timeout"))
    draft, used = llm.research("wheat flour")
    assert draft.allergens_definite == ["wheat"] and "wheat_brings_gluten" in draft.review_note
    assert used == usage()


def test_no_answer_then_a_good_retry():
    llm, inner = checked(None, GOOD)
    draft, _ = llm.research("wheat flour")
    assert draft.model_dump() == GOOD.model_dump() and "No usable answer" in inner.feedback[1]


def test_no_answer_twice_is_no_answer():
    llm, _ = checked(None, None)
    draft, used = llm.research("wheat flour")
    assert draft is None and used.input_tokens == 200


def test_a_first_call_that_is_unavailable_still_raises():
    llm, _ = checked(LLMUnavailable("down"))
    with pytest.raises(LLMUnavailable):
        llm.research("wheat flour")


def test_shadow_mode_checks_but_never_retries_or_changes_the_draft():
    llm, inner = checked(NO_GLUTEN, mode="shadow")
    draft, _ = llm.research("wheat flour")
    assert draft == NO_GLUTEN and inner.feedback == [None]


def test_same_ingredient_passes_through():
    llm, _ = checked()
    assert llm.same_ingredient("a", "b") == (True, usage())


def test_production_research_llm_wraps_by_mode(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert isinstance(production_research_llm(settings()), CheckedResearchLLM)  # shadow by default
    assert production_research_llm(settings(research_checks="retry")).mode == "retry"
    off = production_research_llm(settings(research_checks="off"))
    assert not isinstance(off, CheckedResearchLLM) and off.model_id == "claude-haiku-5-5"


def test_feedback_reaches_the_research_request():
    s = settings()
    plain = build_research_request(s, "sys", "salt", {})
    retry = build_research_request(s, "sys", "salt", {}, feedback="fix <this>")
    assert plain["messages"][0]["content"] == "<ingredient_name>salt</ingredient_name>"
    content = retry["messages"][0]["content"]
    assert content.startswith("<ingredient_name>salt</ingredient_name>")
    assert "<previous_attempt>\nfix &lt;this&gt;\n</previous_attempt>" in content


def test_the_trace_records_both_answers_and_what_the_retry_cost(monkeypatch):
    from test_tracing import FakeLangSmith, turn_on

    monkeypatch.setattr(tracing, "_client", None)
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    llm, _ = checked(NO_GLUTEN, GOOD)
    llm.research("wheat flour")
    tracing.client().flush()
    run = next(r for r in fake.created if r["name"] == "checked research")
    out = dict(run.get("outputs") or {})
    for u in fake.updated:
        if u["id"] == run["id"]:
            out.update(u.get("outputs") or {})
    assert run["inputs"] == {"name": "wheat flour", "model": "claude-haiku-5-5", "mode": "retry",
                             "experiment": "eval-feedback-v1"}
    assert out["experiment"] == "eval-feedback-v1" and out["checks_version"] == "checks-v1"
    assert out["mode"] == "retry" and out["model"] == "claude-haiku-5-5" and out["reasoning_effort"] == "medium"
    assert len(out["prompt_version"]) == 12
    assert set(out["failed_checks"]) == {"name_allergens_flagged", "source_allergens_flagged", "wheat_brings_gluten"} and out["checks"]["answered"] == "pass"
    assert out["attempts"] == 2 and out["retry_failed_checks"] == [] and out["fixed_by_retry"] is True
    assert out["answers_differ"] is True and out["outcome"] == "published"
    assert out["first_draft"]["allergens_definite"] == ["wheat"]
    assert out["final"]["allergens_definite"] == ["wheat", "gluten"]
    assert out["cost_usd"] > 0 and out["latency_ms"] >= 0
