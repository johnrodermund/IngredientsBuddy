"""Allergen web checks: the table, the service (reuse, limits, budget, background run) and review."""

import pytest
from sqlalchemy.exc import IntegrityError

from ingredientsbuddy.models import AllergenCheck

CODE = "0743659188728"


def test_one_running_check_per_product_and_scope(session):
    session.add(AllergenCheck(barcode=CODE, scope=None, status="running", client_hash="a"))
    session.add(AllergenCheck(barcode=CODE, scope="corn", status="running", client_hash="a"))
    session.commit()
    session.add(AllergenCheck(barcode=CODE, scope=None, status="running", client_hash="b"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(AllergenCheck(barcode=CODE, scope=None, status="done", client_hash="b"))
    session.commit()  # only running rows are unique


# -- the service ------------------------------------------------------------------------------

from datetime import UTC, datetime, timedelta  # noqa: E402
from decimal import Decimal  # noqa: E402

from ingredientsbuddy.allergen_check import CheckOutcome, Evidence, Verdict  # noqa: E402
from ingredientsbuddy.allergen_checks import (  # noqa: E402
    CheckRefused,
    approve_check,
    fail_stale,
    latest_visible,
    reject_check,
    run_check,
    start_check,
)
from ingredientsbuddy.config import get_settings  # noqa: E402
from ingredientsbuddy.models import AiSpend, Product  # noqa: E402

NOW = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
RESULT = {"allergens": {"results": [{"key": "peanuts", "label": "Peanuts", "state": "contains", "because": []},
                                    {"key": "corn", "label": "Corn", "state": "may_contain", "because": []}],
                        "unchecked": []}}


def product(session, code=CODE):
    session.add(Product(barcode=code, name="Protein Bar", brand="Promax", ingredients_text="peanuts, corn syrup",
                        result=RESULT))
    session.commit()


def finish(session, check, status="done", cost="0.05", when=NOW):
    check.status, check.cost_usd, check.finished_at, check.created_at = status, Decimal(cost), when, when
    session.commit()
    return check


def test_unknown_product_and_bad_scope_refused(session):
    with pytest.raises(CheckRefused) as e:
        start_check(session, CODE, None, "h", NOW)
    assert e.value.reason == "unknown_product"
    product(session)
    with pytest.raises(CheckRefused) as e:
        start_check(session, CODE, "banana", "h", NOW)
    assert e.value.reason == "bad_scope"


def test_new_check_is_running(session):
    product(session)
    check, new = start_check(session, CODE, "corn", "h", NOW)
    assert new and (check.status, check.scope, check.client_hash) == ("running", "corn", "h")


def test_reuse_recent_done_check(session):
    product(session)
    first, _ = start_check(session, CODE, None, "h", NOW)
    finish(session, first)
    again, new = start_check(session, CODE, None, "other", NOW + timedelta(days=29))
    assert again.id == first.id and not new
    fresh, new = start_check(session, CODE, None, "other", NOW + timedelta(days=31))
    assert new and fresh.id != first.id


def test_all_scope_answers_single_allergen(session):
    product(session)
    first, _ = start_check(session, CODE, None, "h", NOW)
    finish(session, first)
    again, new = start_check(session, CODE, "corn", "h2", NOW)
    assert again.id == first.id and not new


def test_rejected_check_not_reused(session):
    product(session)
    first, _ = start_check(session, CODE, None, "h", NOW)
    finish(session, first, status="rejected")
    again, new = start_check(session, CODE, None, "h", NOW)
    assert new and again.id != first.id


def test_concurrent_start_reuses_running(session):
    product(session)
    first, _ = start_check(session, CODE, None, "h", NOW)
    again, new = start_check(session, CODE, None, "h2", NOW)
    assert again.id == first.id and not new


def test_client_and_daily_limits(session, monkeypatch):
    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY", "2")
    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_DAY", "3")
    get_settings.cache_clear()
    for code in ("0000000000001", "0000000000002", "0000000000003", "0000000000004"):
        product(session, code)
    for code in ("0000000000001", "0000000000002"):
        finish(session, start_check(session, code, None, "a", NOW)[0])
    with pytest.raises(CheckRefused) as e:
        start_check(session, "0000000000003", None, "a", NOW)
    assert e.value.reason == "client_limit"
    finish(session, start_check(session, "0000000000003", None, "b", NOW)[0])
    with pytest.raises(CheckRefused) as e:
        start_check(session, "0000000000004", None, "c", NOW)
    assert e.value.reason == "daily_limit"
    # yesterday's checks don't count
    assert start_check(session, "0000000000004", None, "c", NOW + timedelta(days=1))[1]


def test_budget_limit_uses_check_costs_not_ai_spend(session, monkeypatch):
    monkeypatch.setenv("IB_ALLERGEN_CHECK_DAILY_USD", "0.10")
    get_settings.cache_clear()
    product(session)
    product(session, "0000000000002")
    session.add(AiSpend(day=NOW.date(), usd=Decimal("50")))  # scan research spend is irrelevant
    session.commit()
    finish(session, start_check(session, CODE, None, "a", NOW)[0], cost="0.10")
    with pytest.raises(CheckRefused) as e:
        start_check(session, "0000000000002", None, "b", NOW)
    assert e.value.reason == "budget"


def test_failed_free_check_does_not_count(session, monkeypatch):
    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    product(session)
    finish(session, start_check(session, CODE, None, "a", NOW)[0], status="failed", cost="0")
    assert start_check(session, CODE, None, "a", NOW)[1]


OUTCOME = CheckOutcome(
    [Verdict("peanuts", "contradicted", [Evidence("https://m.example", "Maker", "Peanut free")], "")],
    "Maker says peanut free.", 2, [], 0.04,
)


def test_run_check_stores_result_and_flag(session):
    product(session)
    check, _ = start_check(session, CODE, "peanuts", "h", NOW)
    seen = {}

    def agent(facts, scope):
        seen.update(facts=facts, scope=scope)
        return OUTCOME

    run_check(check.id, agent)
    session.expire_all()
    done = session.get(type(check), check.id)
    assert done.status == "done" and done.disagrees is True and done.searches == 2
    assert done.cost_usd == Decimal("0.04") and done.result_json["summary"] == "Maker says peanut free."
    assert seen["scope"] == ["peanuts"] and seen["facts"].page_states == {"peanuts": "contains", "corn": "may_contain"}


def test_run_check_all_scope_asks_every_allergen(session):
    from ingredientsbuddy.llm import ALLERGEN_KEYS

    product(session)
    check, _ = start_check(session, CODE, None, "h", NOW)
    seen = {}
    run_check(check.id, lambda facts, scope: seen.setdefault("scope", scope) and OUTCOME or OUTCOME)
    assert seen["scope"] == list(ALLERGEN_KEYS)


def test_run_check_failure_marks_failed(session):
    product(session)
    check, _ = start_check(session, CODE, None, "h", NOW)

    def boom(facts, scope):
        raise RuntimeError("network")

    run_check(check.id, boom)
    session.expire_all()
    failed = session.get(type(check), check.id)
    assert (failed.status, failed.error) == ("failed", "RuntimeError")


def test_stale_running_marked_failed(session):
    product(session)
    old, _ = start_check(session, CODE, None, "h", NOW - timedelta(minutes=30))
    old.created_at = NOW - timedelta(minutes=30)
    product(session, "0000000000002")
    recent, _ = start_check(session, "0000000000002", None, "h", NOW)
    recent.created_at = NOW - timedelta(minutes=1)
    session.commit()
    assert fail_stale(session, NOW) == 1
    session.expire_all()
    assert session.get(type(old), old.id).status == "failed"
    assert session.get(type(old), old.id).error == "interrupted"
    assert session.get(type(old), recent.id).status == "running"


def test_approve_reject_and_latest_visible(session):
    product(session)
    check, _ = start_check(session, CODE, None, "h", NOW)
    assert latest_visible(session, CODE) is None  # running isn't shown on the product page
    finish(session, check)
    assert latest_visible(session, CODE).id == check.id
    approve_check(session, check.id, NOW)
    assert session.get(type(check), check.id).status == "reviewed"
    with pytest.raises(CheckRefused):
        reject_check(session, check.id, "", NOW)
    second, _ = start_check(session, CODE, "corn", "h", NOW + timedelta(days=40))
    finish(session, second, when=NOW + timedelta(days=40))
    reject_check(session, second.id, "wrong product", NOW)
    assert latest_visible(session, CODE).id == check.id


# -- review fixes -----------------------------------------------------------------------------


def test_paid_failure_keeps_cost_and_counts(session, monkeypatch):
    from ingredientsbuddy.allergen_check import CheckFailed

    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    product(session)
    check, _ = start_check(session, CODE, None, "a", NOW)

    def paid_then_broke(facts, scope):
        raise CheckFailed("structuring failed", cost_usd=0.03, searches=2)

    run_check(check.id, paid_then_broke)
    session.expire_all()
    failed = session.get(type(check), check.id)
    assert failed.status == "failed" and failed.cost_usd == Decimal("0.03") and failed.searches == 2
    with pytest.raises(CheckRefused) as e:
        start_check(session, CODE, None, "a", NOW)
    assert e.value.reason == "client_limit"


def test_no_database_connection_held_during_agent_call(session):
    from ingredientsbuddy.db import SessionLocal

    product(session)
    check, _ = start_check(session, CODE, None, "h", NOW)
    held = {}

    def agent(facts, scope):
        held["n"] = SessionLocal.kw["bind"].pool.checkedout()
        return OUTCOME

    run_check(check.id, agent)
    assert held["n"] == 0


def test_late_result_does_not_revive_a_failed_check(session):
    from ingredientsbuddy.db import session_scope

    product(session)
    check, _ = start_check(session, CODE, None, "h", NOW)

    def slow(facts, scope):
        with session_scope() as s:  # the page's stale sweep got there first
            s.get(AllergenCheck, check.id).status = "failed"
        return OUTCOME

    run_check(check.id, slow)
    session.expire_all()
    row = session.get(AllergenCheck, check.id)
    assert row.status == "failed" and row.cost_usd == Decimal("0.04")  # spend still counted


def test_stale_limit_longer_than_slowest_check():
    from ingredientsbuddy.allergen_check import MAX_ROUNDS
    from ingredientsbuddy.allergen_checks import STALE_AFTER

    worst = (MAX_ROUNDS + 1) * 2 * 90  # every call: 90 s timeout, one retry
    assert STALE_AFTER.total_seconds() > worst
