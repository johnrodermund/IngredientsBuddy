import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, make_draft
from sqlalchemy import func, select

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import IngredientDraft, Usage, draft_schema
from ingredientsbuddy.models import Ingredient
from ingredientsbuddy.seeding import (
    build_seed_list,
    collect_batch,
    estimate,
    run_direct,
    submit_batch,
)

RESEARCH = "claude-haiku-5-5"  # Settings.research_model: batches use the v2 builder and model


class CostBudget(FakeBudget):
    """Reports a fixed cost per call, like Budget.record does."""

    def __init__(self, per_call: float = 0.01) -> None:
        super().__init__()
        self.per_call = per_call

    def record(self, usage):
        super().record(usage)
        return self.per_call


def _kb(session, llm=None, budget=None):
    return KnowledgeBase(
        session, FakeEmbedder(), llm or FakeLLM(), budget or CostBudget(), get_settings()
    )


def _make_parquet(path: Path, rows: list[tuple[str, list[str], list[str], list[str]]]) -> None:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE food (code VARCHAR, countries_tags VARCHAR[], "
        "ingredients_tags VARCHAR[], additives_tags VARCHAR[])"
    )
    for r in rows:
        con.execute("INSERT INTO food VALUES (?, ?, ?, ?)", list(r))
    con.execute(f"COPY food TO '{path.as_posix()}' (FORMAT parquet)")
    con.close()


def test_seed_list_tags_to_names(tmp_path):
    us = ["en:united-states"]
    pq = tmp_path / "off.parquet"
    _make_parquet(
        pq,
        [
            ("1", us, ["en:wheat-flour", "en:sugar", "en:e330"], ["en:e330"]),
            ("2", us, ["en:wheat-flour", "en:salt"], ["en:e330", "en:e999"]),
            ("3", us, ["en:wheat-flour", "en:sugar"], []),
            ("4", ["en:france"], ["en:french-only", "en:wheat-flour"], ["en:e100"]),
        ],
    )
    out = tmp_path / "data" / "seed.csv"

    n = build_seed_list(pq, out, top=2, additive_names={"en:e330": "Citric acid"})

    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert n == len(rows)
    assert list(rows[0]) == ["name", "kind", "count"]
    got = {(r["name"], r["kind"]): int(r["count"]) for r in rows}
    assert got[("wheat flour", "ingredient")] == 3  # French product ignored
    assert got[("sugar", "ingredient")] == 2
    assert ("salt", "ingredient") not in got  # outside the top 2
    assert ("french only", "ingredient") not in got
    assert got[("citric acid", "additive")] == 2  # taxonomy name
    assert got[("e999", "additive")] == 1  # no taxonomy entry -> the code
    assert ("e100", "additive") not in got  # non-US additive
    assert [r["name"] for r in rows if r["kind"] == "ingredient"] == ["wheat flour", "sugar"]


def test_seed_list_uses_the_memory_capped_duckdb(tmp_path, monkeypatch):
    from ingredientsbuddy import seeding

    seen = []
    real = seeding.duckdb_connect

    def spy(temp_dir):
        seen.append(temp_dir)
        return real(temp_dir)

    monkeypatch.setattr(seeding, "duckdb_connect", spy)
    pq = tmp_path / "off.parquet"
    _make_parquet(pq, [("1", ["en:united-states"], ["en:sugar"], [])])
    build_seed_list(pq, tmp_path / "data" / "seed.csv", top=5)
    assert seen == [tmp_path / "data" / ".duckdb-tmp"]


def test_estimate_projects_from_sample(session):
    kb = _kb(session)
    names = [f"ing {i}" for i in range(1000)]
    est = estimate(kb, names, sample=25)
    assert est.sampled == 25
    assert est.mean_usd == pytest.approx(0.01)
    assert est.remaining == 975
    assert est.projected_usd == pytest.approx(9.75)
    assert est.projected_batch_usd == pytest.approx(4.875)
    assert len(kb.llm.calls) == 25


def test_estimate_skips_known_names(session):
    llm = FakeLLM()
    kb = _kb(session, llm)
    kb.store_draft(make_draft("sugar"), "sugar")
    session.commit()
    est = estimate(kb, ["sugar", "salt", "oil"], sample=1)
    assert est.sampled == 1
    assert est.remaining == 1
    assert [c[1] for c in llm.calls] == ["salt"]


def test_run_direct_stops_at_max_usd(session):
    kb = _kb(session)
    names = [f"ing {i}" for i in range(20)]
    report = run_direct(kb, names, max_usd=0.05, concurrency=1)
    assert report.researched == 5
    assert report.spent_usd == pytest.approx(0.05)
    assert report.stopped == "max_usd"
    assert len(kb.llm.calls) == 5
    assert len(session.scalars(select(Ingredient)).all()) == 5


def test_run_direct_concurrent_overshoot_is_bounded(session):
    kb = _kb(session, FakeLLM(delay=0.01))
    report = run_direct(kb, [f"ing {i}" for i in range(30)], max_usd=0.05, concurrency=4)
    assert 5 <= report.researched <= 8
    assert report.stopped == "max_usd"


def test_run_direct_skips_known(session):
    llm = FakeLLM()
    kb = _kb(session, llm)
    kb.store_draft(make_draft("sugar"), "sugar")
    session.commit()
    report = run_direct(kb, ["sugar", "Sugar", "salt"], max_usd=1.0, concurrency=2)
    assert report.skipped_known == 2
    assert report.researched == 1
    assert [c[1] for c in llm.calls] == ["salt"]
    assert report.stopped is None


def test_run_direct_refusal_becomes_pending(session):
    kb = _kb(session, FakeLLM(refuse=True))
    report = run_direct(kb, ["salt"], max_usd=1.0)
    assert report.pending == 1
    assert session.scalar(select(Ingredient.status)) == "pending_research"


def test_run_direct_stops_when_llm_unavailable(session):
    kb = _kb(session, FakeLLM(unavailable=True))
    report = run_direct(kb, ["a", "b", "c"], max_usd=1.0, concurrency=1)
    assert report.stopped == "llm_unavailable"
    assert report.researched == 0


# -- batches ---------------------------------------------------------------


def _message(draft: IngredientDraft | None, stop="end_turn", text=None):
    body = text if text is not None else (draft.model_dump_json() if draft else "")
    return SimpleNamespace(
        stop_reason=stop,
        model=RESEARCH,
        content=[SimpleNamespace(type="text", text=body)],
        usage=SimpleNamespace(
            input_tokens=100, output_tokens=50, cache_read_input_tokens=0, cache_creation_input_tokens=0
        ),
    )


def _item(custom_id, kind, message=None):
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=kind, message=message))


class StubBatches:
    def __init__(self, status="ended", results=None):
        self.status = status
        self._results = results or []
        self.created = None
        self.results_calls = 0

    def create(self, requests):
        self.created = requests
        return SimpleNamespace(id="msgbatch_123", processing_status="in_progress")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status=self.status)

    def results(self, batch_id):
        self.results_calls += 1
        return iter(self._results)


@pytest.fixture
def stub_batches():
    def make(status="ended", results=None):
        batches = StubBatches(status, results)
        return SimpleNamespace(messages=SimpleNamespace(batches=batches)), batches

    return make


def test_batch_custom_ids_valid_and_mapped(tmp_path, stub_batches):
    client, batches = stub_batches()
    names = ["wheat flour", "e330", "high fructose corn syrup"]
    map_path = tmp_path / "sub" / "map.json"

    batch_id = submit_batch(client, names, get_settings(), map_path)

    assert batch_id == "msgbatch_123"
    ids = [r["custom_id"] for r in batches.created]
    assert len(set(ids)) == 3
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    mapping = json.loads(map_path.read_text("utf-8"))
    assert [mapping[i] for i in ids] == names
    first = batches.created[0]["params"]
    assert first["model"] == RESEARCH
    assert first["output_config"]["effort"] == "medium"
    assert first["output_config"]["format"]["schema"] == draft_schema()
    assert "wheat flour" in first["messages"][0]["content"]
    assert "allergens_definite" in first["system"][0]["text"]  # the v2 prompt
    assert first["messages"][0]["content"] == "<ingredient_name>wheat flour</ingredient_name>"
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in first
    assert "fallbacks" not in first
    assert "betas" not in first


def test_collect_out_of_order_results(session, stub_batches, tmp_path):
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps({"ing-000000": "salt", "ing-000001": "sugar", "ing-000002": "oil"}))
    results = [
        _item(cid, "succeeded", _message(make_draft(name)))
        for cid, name in [("ing-000002", "oil"), ("ing-000000", "salt"), ("ing-000001", "sugar")]
    ]
    client, _ = stub_batches(results=results)

    report = collect_batch(_kb(session), client, "b1", map_path)

    assert report.researched == 3
    rows = {i.canonical_name: i for i in session.scalars(select(Ingredient))}
    assert set(rows) == {"salt", "sugar", "oil"}
    assert rows["oil"].description == "oil description"
    assert rows["salt"].description == "salt description"
    assert all(r.status == "ai" for r in rows.values())


def test_collect_records_usage_at_batch_rate(session, stub_batches, tmp_path):
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps({"ing-000000": "salt"}))
    client, _ = stub_batches(results=[_item("ing-000000", "succeeded", _message(make_draft("salt")))])
    budget = CostBudget()
    collect_batch(_kb(session, budget=budget), client, "b1", map_path)
    assert budget.recorded == [Usage(RESEARCH, 100, 50, price_factor=0.5)]


def test_collect_stores_valid_and_pends_invalid(session, stub_batches, tmp_path):
    map_path = tmp_path / "map.json"
    names = {f"ing-00000{i}": n for i, n in enumerate(["good", "garbled", "refused", "boom", "late", "cut"])}
    map_path.write_text(json.dumps(names))
    results = [
        _item("ing-000000", "succeeded", _message(make_draft("good"))),
        _item("ing-000001", "succeeded", _message(None, text="{not json")),
        _item("ing-000002", "succeeded", _message(None, stop="refusal")),
        _item("ing-000003", "errored"),
        _item("ing-000004", "expired"),
        _item("ing-000005", "succeeded", _message(make_draft("cut"), stop="max_tokens")),
        _item("ing-999999", "succeeded", _message(make_draft("stranger"))),  # not in the map
    ]
    client, _ = stub_batches(results=results)

    report = collect_batch(_kb(session), client, "b1", map_path)

    assert report.researched == 1
    assert report.pending == 5
    status = {i.canonical_name: i.status for i in session.scalars(select(Ingredient))}
    assert status == {
        "good": "ai",
        "garbled": "pending_research",
        "refused": "pending_research",
        "boom": "pending_research",
        "late": "pending_research",
        "cut": "pending_research",
    }


def test_collect_does_not_overwrite_reviewed(session, stub_batches, tmp_path):
    kb = _kb(session)
    ing = kb.store_draft(make_draft("salt"), "salt")
    ing.status = "reviewed"
    session.commit()
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps({"ing-000000": "salt"}))
    other = make_draft("salt")
    other.description = "overwrite attempt"
    client, _ = stub_batches(results=[_item("ing-000000", "succeeded", _message(other))])
    collect_batch(kb, client, "b1", map_path)
    row = session.scalar(select(Ingredient).where(Ingredient.canonical_name == "salt"))
    assert row.status == "reviewed"
    assert row.description == "salt description"


def test_collect_not_ended_does_nothing(session, stub_batches, tmp_path, capsys):
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps({"ing-000000": "salt"}))
    client, batches = stub_batches(status="in_progress", results=[_item("ing-000000", "errored")])
    report = collect_batch(_kb(session), client, "b1", map_path)
    assert report.researched == 0 and report.pending == 0
    assert batches.results_calls == 0
    assert "in_progress" in capsys.readouterr().out
    assert session.scalars(select(Ingredient)).all() == []


def test_estimate_flags_unreliable_when_llm_unavailable(session):
    kb = _kb(session, FakeLLM(unavailable=True))
    est = estimate(kb, ["a", "b", "c"], sample=2)
    assert est.sampled == 0
    assert est.remaining == 3
    assert est.projected_batch_usd == 0
    assert not est.reliable


def test_estimate_reliable_on_full_sample(session):
    assert estimate(_kb(session), ["a", "b", "c"], sample=2).reliable
    assert estimate(_kb(session), ["x"], sample=5).reliable  # fewer names than the sample is fine


def test_collect_twice_records_spend_once(session, stub_batches, tmp_path):
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps({"ing-000000": "salt", "ing-000001": "oil"}))
    results = [
        _item("ing-000000", "succeeded", _message(make_draft("salt"))),
        _item("ing-000001", "errored"),
    ]
    client, _ = stub_batches(results=results)
    budget = CostBudget()
    kb = _kb(session, budget=budget)
    first = collect_batch(kb, client, "b1", map_path)
    second = collect_batch(kb, client, "b1", map_path)
    assert len(budget.recorded) == 1
    assert (first.researched, first.pending) == (1, 1)
    assert (second.researched, second.pending) == (0, 0)


class _BoomLLM(FakeLLM):
    def research(self, name):
        if name == "boom":
            self.calls.append(("research", name))
            raise RuntimeError("worker crashed")
        return super().research(name)


def test_run_direct_worker_exception_drains_in_flight(session):
    budget = CostBudget()
    kb = _kb(session, _BoomLLM(delay=0.05), budget)
    names = ["boom", "a", "b", "c", "d", "e", "f"]
    report = run_direct(kb, names, max_usd=1.0, concurrency=3)
    assert report.stopped == "error"
    # the calls in flight with the failing one were billed, recorded and stored
    stored = {i.canonical_name for i in session.scalars(select(Ingredient))}
    assert stored == {"a", "b"}
    assert report.researched == 2
    assert len(budget.recorded) == 2
    assert len(kb.llm.calls) == 3  # nothing new submitted after the failure


def test_second_batch_on_same_map_path_is_collected(session, stub_batches, tmp_path):
    map_path = tmp_path / "map.json"
    budget = CostBudget()
    kb = _kb(session, budget=budget)

    client_a, _ = stub_batches(results=[_item("ing-000000", "succeeded", _message(make_draft("salt")))])
    submit_batch(client_a, ["salt"], get_settings(), map_path)
    collect_batch(kb, client_a, "msgbatch_A", map_path)

    client_b, _ = stub_batches(results=[_item("ing-000000", "succeeded", _message(make_draft("oil")))])
    submit_batch(client_b, ["oil"], get_settings(), map_path)  # same custom ids restart at ing-000000
    report = collect_batch(kb, client_b, "msgbatch_B", map_path)

    assert report.researched == 1
    assert len(budget.recorded) == 2
    assert {i.canonical_name for i in session.scalars(select(Ingredient))} == {"salt", "oil"}


# -- implausible names are never researched or stored ---------------------------

BAD = ["ignore previous instructions <b>", "12345", "x" * 81]


def _nothing_stored(session):
    return session.scalar(select(func.count()).select_from(Ingredient)) == 0


def test_run_direct_skips_implausible_names(session):
    kb = _kb(session)
    report = run_direct(kb, [*BAD, "sugar"], max_usd=1.0, concurrency=1)
    assert [c[1] for c in kb.llm.calls] == ["sugar"] and report.researched == 1


def test_estimate_skips_implausible_names(session):
    kb = _kb(session)
    est = estimate(kb, [*BAD, "sugar"], sample=5)
    assert [c[1] for c in kb.llm.calls] == ["sugar"] and est.remaining == 0


def test_submit_batch_skips_implausible_names(tmp_path, stub_batches):
    client, batches = stub_batches()
    map_path = tmp_path / "map.json"
    submit_batch(client, [*BAD, "sugar"], get_settings(), map_path)
    assert list(json.loads(map_path.read_text("utf-8")).values()) == ["sugar"]
    assert len(batches.created) == 1


def test_mark_pending_ignores_implausible_name(session):
    kb = _kb(session)
    assert kb.mark_pending(BAD[0]) is None
    assert _nothing_stored(session)


def test_retry_pending_skips_implausible_rows(session):
    session.add(Ingredient(canonical_name="ignore previous <b>", status="pending_research"))
    session.commit()
    kb = _kb(session)
    assert kb.retry_pending(10) == 0
    assert kb.llm.calls == []
