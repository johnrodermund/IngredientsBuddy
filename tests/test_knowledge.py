import threading

import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, angled, make_draft
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.models import Ingredient, IngredientAlias


def make_kb(session, embedder=None, llm=None, budget=None):
    return KnowledgeBase(
        session,
        embedder or FakeEmbedder(),
        llm or FakeLLM(),
        budget or FakeBudget(),
        get_settings(),
    )


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def budget():
    return FakeBudget()


@pytest.fixture
def embedder():
    return FakeEmbedder(
        {
            "ascorbic acid": angled(0),
            "vitamin c": angled(0),
            "ascorbate": angled(18),  # cos 0.951 -> accept
            "l-ascorbic": angled(32),  # cos 0.848 -> borderline
        }
    )


@pytest.fixture
def kb(session, embedder, llm, budget):
    return make_kb(session, embedder, llm, budget)


def seed(kb, name, aliases=()):
    kb.store_draft(make_draft(name, list(aliases)), name)
    kb.session.commit()


def aliases_of(session):
    return set(session.scalars(select(IngredientAlias.name)))


def test_exact_alias_reused_without_llm(kb, llm):
    seed(kb, "ascorbic acid", ["vitamin c"])
    res = kb.resolve("Vitamin C", "")
    assert res.how == "exact"
    assert res.info.canonical_name == "ascorbic acid"
    assert llm.calls == []


def test_times_seen_increments(kb):
    seed(kb, "ascorbic acid")
    kb.resolve("ascorbic acid", "")
    res = kb.resolve("ascorbic acid", "")
    assert kb.session.scalar(select(Ingredient.times_seen)) == 2
    assert res.how == "exact"


def test_close_vector_match_reused_and_alias_added(kb, llm, session):
    seed(kb, "ascorbic acid")
    res = kb.resolve("ascorbate", "")
    assert res.how == "vector"
    assert res.info.canonical_name == "ascorbic acid"
    assert "ascorbate" in aliases_of(session)
    assert llm.calls == []
    assert kb.resolve("ascorbate", "").how == "exact"


def test_borderline_asks_haiku(session, embedder, budget):
    llm = FakeLLM(same=True)
    kb = make_kb(session, embedder, llm, budget)
    seed(kb, "ascorbic acid")
    res = kb.resolve("l-ascorbic", "")
    assert res.how == "confirmed"
    assert llm.calls == [("same", "l-ascorbic", "ascorbic acid")]
    assert len(budget.recorded) == 1
    assert "l-ascorbic" in aliases_of(session)


def test_borderline_rejected_falls_through_to_research(session, embedder, budget):
    llm = FakeLLM(same=False)
    kb = make_kb(session, embedder, llm, budget)
    seed(kb, "ascorbic acid")
    res = kb.resolve("l-ascorbic", "")
    assert res.how == "new"
    assert [c[0] for c in llm.calls] == ["same", "research"]
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 2


def test_borderline_without_budget_skips_llm(session, embedder):
    llm = FakeLLM(same=True)
    budget = FakeBudget()
    kb = make_kb(session, embedder, llm, budget)
    seed(kb, "ascorbic acid")
    budget.allow = False
    assert kb.resolve("l-ascorbic", "").how == "pending"
    assert llm.calls == []


def test_new_ingredient_researched_and_stored(session, budget):
    llm = FakeLLM({"allulose": make_draft("Allulose", ["psicose"])})
    kb = make_kb(session, llm=llm, budget=budget)
    res = kb.resolve("allulose", "snack bar")
    assert res.how == "new"
    assert res.info.status == "ai"
    assert res.info.canonical_name == "allulose"
    assert llm.calls == [("research", "allulose", "snack bar")]
    assert len(budget.recorded) == 1
    assert {"allulose", "psicose"} <= aliases_of(session)
    assert kb.resolve("psicose", "").how == "exact"


def test_budget_exhausted_creates_pending(session):
    llm = FakeLLM()
    kb = make_kb(session, llm=llm, budget=FakeBudget(allow=False))
    res = kb.resolve("xanthan gum", "")
    assert res.how == "pending"
    assert res.info.status == "pending_research"
    assert llm.calls == []
    assert "xanthan gum" in aliases_of(session)


@pytest.mark.parametrize("kwargs", [{"unavailable": True}, {"refuse": True}])
def test_llm_failure_or_refusal_creates_pending(session, kwargs):
    kb = make_kb(session, llm=FakeLLM(**kwargs))
    res = kb.resolve("xanthan gum", "")
    assert res.how == "pending"
    assert res.info.status == "pending_research"


def test_retry_pending_fills_row_in_place(session, budget):
    kb = make_kb(session, llm=FakeLLM(unavailable=True), budget=budget)
    first = kb.resolve("xanthan gum", "").info
    second = kb.resolve("guar gum", "").info
    kb.llm = FakeLLM({"xanthan gum": make_draft("xanthan gum", ["e415"])})
    assert kb.retry_pending(10) == 2
    rows = {i.id: i for i in session.scalars(select(Ingredient))}
    assert rows[first.id].status == "ai" and rows[second.id].status == "ai"
    assert rows[first.id].description == "xanthan gum description"
    assert {"xanthan gum", "e415"} <= aliases_of(session)
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 2


def test_retry_pending_stops_when_budget_runs_out(session):
    kb = make_kb(session, llm=FakeLLM(unavailable=True))
    kb.resolve("xanthan gum", "")
    kb.resolve("guar gum", "")
    kb.llm = FakeLLM()

    class OneShot(FakeBudget):
        def can_spend(self):
            return len(self.recorded) < 1

    kb.budget = OneShot()
    assert kb.retry_pending(10) == 1
    statuses = sorted(session.scalars(select(Ingredient.status)))
    assert statuses == ["ai", "pending_research"]


def test_concurrent_new_ingredient_researched_once(engine, session):
    llm = FakeLLM(delay=0.4)
    embedder = FakeEmbedder()
    results, errors = [], []
    barrier = threading.Barrier(2)

    def worker():
        try:
            with Session(engine) as s:
                kb = make_kb(s, embedder=embedder, llm=llm)
                barrier.wait()
                results.append(kb.resolve("allulose", "").how)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert [c for c in llm.calls if c[0] == "research"] == [("research", "allulose", "")]
    assert sorted(results) == ["exact", "new"]
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 1
