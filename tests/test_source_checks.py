"""Ingredient source web checks as a service: open ingredients, start (reuse, limits, own budget),
background run, stale sweep, per-claim review and the per-ingredient source lines."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM, make_draft
from sqlalchemy import select

from ingredientsbuddy import allergen_checks
from ingredientsbuddy.allergen_check import CheckFailed
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.models import (
    AiSpend,
    AllergenCheck,
    Ingredient,
    Product,
    ProductIngredientSource,
    SourceCheck,
)
from ingredientsbuddy.scan import ScanDeps, ScanResult, build_result
from ingredientsbuddy.scoring.engine import load_rules
from ingredientsbuddy.scoring.nova import load_nova_markers
from ingredientsbuddy.source_check import OpenIngredient, SourceClaim, SourceOutcome
from ingredientsbuddy.source_checks import (
    CheckRefused,
    approve_all,
    approve_claim,
    fail_stale,
    latest_checks,
    open_ingredients,
    reject_claim,
    run_check,
    source_lines,
    start_check,
)

CODE = "0743659188728"
NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
STARCHES = ["corn", "wheat", "potato", "tapioca"]
LABEL = "maltodextrin, modified starch (corn), sugar, salt"
DRAFTS = {
    "maltodextrin": make_draft("maltodextrin", step=3, source_materials=STARCHES, source_unclear=True),
    "modified starch": make_draft("modified starch", step=3, source_materials=STARCHES, source_unclear=True),
    "sugar": make_draft("sugar", step=3, source_materials=["cane", "beet"], source_unclear=True),
    "salt": make_draft("salt", step=2, source_materials=["salt"]),
}


@pytest.fixture
def deps():
    settings = get_settings()
    embedder, llm = FakeEmbedder(), FakeLLM(DRAFTS)
    return ScanDeps(
        off=None,  # type: ignore[arg-type]  # build_result never fetches
        kb_factory=lambda s: KnowledgeBase(s, embedder, llm, FakeBudget(), settings),
        rules=load_rules(),
        markers=load_nova_markers(),
    )


def make(session, deps, code=CODE, text=LABEL) -> tuple[Product, ScanResult]:
    product = session.get(Product, code)
    if product is None:
        product = Product(barcode=code, name="Snack", brand="Brandx", ingredients_text=text)
        session.add(product)
    product.ingredients_text = text
    session.commit()
    return product, build_result(session, deps, product)


def iid(session, name) -> int:
    return session.scalars(select(Ingredient.id).where(Ingredient.canonical_name == name)).one()


def finish(session, check_id, status="done", cost="0.05", when=NOW):
    check = session.get(SourceCheck, check_id)
    check.status, check.cost_usd, check.finished_at, check.created_at = status, Decimal(cost), when, when
    session.commit()
    return check


def done_check(session, scope=None, when=NOW, code=CODE, covered=None) -> SourceCheck:
    check = SourceCheck(barcode=code, scope=scope, status="done", client_hash="h", created_at=when, finished_at=when,
                        covered=covered)
    session.add(check)
    session.commit()
    return check


def web_claim(session, check, ingredient_id, source, status="unreviewed", label_name="x") -> ProductIngredientSource:
    row = ProductIngredientSource(
        barcode=check.barcode, ingredient_id=ingredient_id, label_name=label_name, source_material=source,
        evidence="web", quote=f"made from {source}", url="https://brandx.example", title="Brandx",
        status=status, check_id=check.id,
    )
    session.add(row)
    session.commit()
    return row


def claims_of(session, check_id):
    return session.scalars(
        select(ProductIngredientSource).where(ProductIngredientSource.check_id == check_id)
        .order_by(ProductIngredientSource.id)
    ).all()


# -- open ingredients -------------------------------------------------------------------------


def test_open_ingredients_are_eligible_items_with_no_stated_source(session, deps):
    _, result = make(session, deps)
    assert open_ingredients(result) == [
        OpenIngredient(iid(session, "maltodextrin"), "maltodextrin", tuple(STARCHES)),
        OpenIngredient(iid(session, "sugar"), "sugar", ("cane", "beet")),
    ]


def test_open_ingredients_one_per_ingredient(session, deps):
    _, result = make(session, deps, text="maltodextrin, sugar, maltodextrin, sugar (cane), salt")
    # maltodextrin listed twice: once; sugar stated by one of its listings: not open
    assert open_ingredients(result) == [OpenIngredient(iid(session, "maltodextrin"), "maltodextrin", tuple(STARCHES))]


# -- start: scope, reuse, join ----------------------------------------------------------------


def test_scope_must_be_an_open_ingredient(session, deps):
    product, _ = make(session, deps)
    settings = get_settings()
    for scope in (iid(session, "modified starch"), iid(session, "salt"), 999999):
        with pytest.raises(CheckRefused) as e:
            start_check(session, settings, product, scope, "h", NOW)
        assert e.value.reason == "bad_scope"
    nothing_open, _ = make(session, deps, code="0000000000002", text="modified starch (corn), salt")
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, nothing_open, None, "h", NOW)
    assert e.value.reason == "bad_scope"
    no_result = Product(barcode="0000000000003", name="Bare")
    session.add(no_result)
    session.commit()
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, no_result, None, "h", NOW)
    assert e.value.reason == "bad_scope"


def test_new_check_is_running(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    check_id, new = start_check(session, get_settings(), product, malto, "h", NOW)
    check = session.get(SourceCheck, check_id)
    assert new and (check.status, check.scope, check.client_hash, check.barcode) == ("running", malto, "h", CODE)
    assert check.model == get_settings().source_check_model and check.created_at == NOW


def test_all_request_after_everything_was_checked_is_refused(session, deps):
    product, _ = make(session, deps)
    settings = get_settings()
    first, _ = start_check(session, settings, product, None, "h", NOW)
    finish(session, first)  # found nothing: both lines are checked_none, none open
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, product, None, "other", NOW + timedelta(days=29))
    assert e.value.reason == "nothing_open"
    assert session.scalars(select(SourceCheck.id)).all() == [first]


def test_all_request_after_the_reuse_window_asks_again(session, deps):
    product, _ = make(session, deps)
    settings = get_settings()
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    first, _ = start_check(session, settings, product, None, "h", NOW)
    finish(session, first)  # found nothing: both checked_none
    later = NOW + timedelta(days=31)
    again, new = start_check(session, settings, product, None, "other", later)
    assert new and again != first and session.get(SourceCheck, again).covered == [malto, sugar]
    finish(session, again, when=later)
    assert latest_checks(session, CODE, [malto, sugar]) == {malto: session.get(SourceCheck, again),
                                                            sugar: session.get(SourceCheck, again)}
    assert start_check(session, settings, product, malto, "h3", later) == (again, False)


def test_single_request_after_the_reuse_window_asks_again(session, deps):
    product, result = make(session, deps)
    settings = get_settings()
    malto = iid(session, "maltodextrin")
    first, _ = start_check(session, settings, product, malto, "h", NOW)
    finish(session, first)
    later = NOW + timedelta(days=31)
    again, new = start_check(session, settings, product, malto, "h", later)
    assert new and again != first and session.get(SourceCheck, again).covered == [malto]
    finish(session, again, when=later)
    line = source_lines(session, product, result, later)[malto]
    assert (line.state, line.checked_on) == ("checked_none", later.date())


def test_all_scope_answers_single_ingredient_but_not_the_reverse(session, deps):
    product, _ = make(session, deps)
    settings = get_settings()
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    single, _ = start_check(session, settings, product, malto, "h", NOW)
    finish(session, single)
    every, new = start_check(session, settings, product, None, "h", NOW)
    assert new and every != single  # one ingredient's check does not answer "all"
    assert session.get(SourceCheck, every).covered == [sugar]  # maltodextrin was checked already
    finish(session, every)
    assert start_check(session, settings, product, sugar, "h2", NOW) == (every, False)


def test_failed_check_not_reused(session, deps):
    product, _ = make(session, deps)
    first, _ = start_check(session, get_settings(), product, None, "h", NOW)
    finish(session, first, status="failed")
    again, new = start_check(session, get_settings(), product, None, "h", NOW)
    assert new and again != first


def test_running_check_is_joined(session, deps):
    product, _ = make(session, deps)
    first, _ = start_check(session, get_settings(), product, None, "h", NOW)
    assert start_check(session, get_settings(), product, None, "h2", NOW) == (first, False)


# -- limits and budget: source_check rows only ------------------------------------------------


def test_client_and_daily_limits(session, deps, monkeypatch):
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_CLIENT_PER_DAY", "2")
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_DAY", "3")
    get_settings.cache_clear()
    settings = get_settings()
    products = [make(session, deps, code=f"000000000000{n}")[0] for n in range(1, 5)]
    for _ in range(5):  # allergen checks don't count against source check limits
        session.add(AllergenCheck(barcode=products[0].barcode, status="done", client_hash="a", created_at=NOW,
                                  cost_usd=Decimal("0.05")))
    session.commit()
    for p in products[:2]:
        finish(session, start_check(session, settings, p, None, "a", NOW)[0])
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, products[2], None, "a", NOW)
    assert e.value.reason == "client_limit"
    finish(session, start_check(session, settings, products[2], None, "b", NOW)[0])
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, products[3], None, "c", NOW)
    assert e.value.reason == "daily_limit"
    assert start_check(session, settings, products[3], None, "c", NOW + timedelta(days=1))[1]  # a new day


def test_source_checks_do_not_count_against_allergen_limits(session, deps, monkeypatch):
    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    product, _ = make(session, deps)
    finish(session, start_check(session, get_settings(), product, None, "a", NOW)[0])
    assert allergen_checks.start_check(session, CODE, None, "a", NOW)[1]


def test_budget_uses_source_check_costs_only(session, deps, monkeypatch):
    monkeypatch.setenv("IB_SOURCE_CHECK_DAILY_USD", "0.10")
    get_settings.cache_clear()
    settings = get_settings()
    first, _ = make(session, deps)
    second, _ = make(session, deps, code="0000000000002")
    session.add(AiSpend(day=NOW.date(), usd=Decimal(50)))  # scan research spend is irrelevant
    session.add(AllergenCheck(barcode=CODE, status="done", client_hash="z", created_at=NOW, cost_usd=Decimal(9)))
    session.commit()
    check_id, new = start_check(session, settings, first, None, "a", NOW)
    assert new  # allergen spend doesn't count
    finish(session, check_id, cost="0.10")
    with pytest.raises(CheckRefused) as e:
        start_check(session, settings, second, None, "b", NOW)
    assert e.value.reason == "budget"


def test_failed_free_check_does_not_count(session, deps, monkeypatch):
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    product, _ = make(session, deps)
    finish(session, start_check(session, get_settings(), product, None, "a", NOW)[0], status="failed", cost="0")
    assert start_check(session, get_settings(), product, None, "a", NOW)[1]


# -- running a check --------------------------------------------------------------------------


def outcome(*claims, cost=0.04, searches=2):
    return SourceOutcome(list(claims), "Brandx says corn.", "claude-haiku-5-5", searches, cost)


def test_run_check_stores_claims_as_unreviewed(session, deps):
    product, _ = make(session, deps)
    before = dict(product.result)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    check_id, _ = start_check(session, get_settings(), product, None, "h", NOW)
    seen = {}

    def agent(facts, scope):
        seen.update(facts=facts, scope=scope)
        return outcome(SourceClaim(malto, "corn", "Our maltodextrin is from corn.", "https://brandx.example", "FAQ"))

    run_check(check_id, agent)
    session.expire_all()
    check = session.get(SourceCheck, check_id)
    assert (check.status, check.flagged, check.searches, check.cost_usd) == ("done", False, 2, Decimal("0.04"))
    assert check.finished_at is not None and check.error is None
    assert [s.ingredient_id for s in seen["scope"]] == [malto, sugar]
    assert (seen["facts"].barcode, seen["facts"].name, seen["facts"].brand) == (CODE, "Snack", "Brandx")
    assert seen["facts"].page_states["wheat"] == "may_contain"
    [row] = claims_of(session, check_id)
    assert (row.barcode, row.ingredient_id, row.label_name, row.source_material, row.matched) == (
        CODE, malto, "maltodextrin", "corn", True)
    assert (row.evidence, row.status, row.quote, row.url, row.title) == (
        "web", "unreviewed", "Our maltodextrin is from corn.", "https://brandx.example", "FAQ")
    session.refresh(product)
    assert product.result == before  # a web check never touches our result or allergen data


def test_run_check_single_scope_asks_one_ingredient(session, deps):
    product, _ = make(session, deps)
    sugar = iid(session, "sugar")
    check_id, _ = start_check(session, get_settings(), product, sugar, "h", NOW)
    seen = {}
    run_check(check_id, lambda facts, scope: seen.setdefault("scope", scope) and outcome())
    assert seen["scope"] == [OpenIngredient(sugar, "sugar", ("cane", "beet"))]


def test_run_check_failure_marks_failed_and_writes_no_claims(session, deps):
    product, _ = make(session, deps)
    check_id, _ = start_check(session, get_settings(), product, None, "h", NOW)

    def paid_then_broke(facts, scope):
        raise CheckFailed("structuring failed", cost_usd=0.03, searches=2)

    run_check(check_id, paid_then_broke)
    session.expire_all()
    check = session.get(SourceCheck, check_id)
    assert (check.status, check.error, check.cost_usd, check.searches) == ("failed", "CheckFailed", Decimal("0.03"), 2)
    assert claims_of(session, check_id) == []


def test_no_database_connection_held_during_agent_call(session, deps):
    from ingredientsbuddy.db import SessionLocal

    product, _ = make(session, deps)
    check_id, _ = start_check(session, get_settings(), product, None, "h", NOW)
    held = {}

    def agent(facts, scope):
        held["n"] = SessionLocal.kw["bind"].pool.checkedout()
        return outcome()

    run_check(check_id, agent)
    assert held["n"] == 0


def test_late_result_does_not_revive_a_failed_check(session, deps):
    from ingredientsbuddy.db import session_scope

    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    check_id, _ = start_check(session, get_settings(), product, None, "h", NOW)

    def slow(facts, scope):
        with session_scope() as s:  # the stale sweep got there first
            s.get(SourceCheck, check_id).status = "failed"
        return outcome(SourceClaim(malto, "corn", "q", "https://u.example", "t"))

    run_check(check_id, slow)
    session.expire_all()
    check = session.get(SourceCheck, check_id)
    assert check.status == "failed" and check.cost_usd == Decimal("0.04")  # spend still counted
    assert claims_of(session, check_id) == []


def test_stale_running_marked_failed(session, deps):
    product, _ = make(session, deps)
    other, _ = make(session, deps, code="0000000000002")
    old, _ = start_check(session, get_settings(), product, None, "h", NOW - timedelta(minutes=30))
    recent, _ = start_check(session, get_settings(), other, None, "h", NOW - timedelta(minutes=1))
    session.add(AllergenCheck(barcode=CODE, status="running", client_hash="h", created_at=NOW - timedelta(hours=1)))
    session.commit()
    assert fail_stale(session, NOW) == 1  # source checks only
    session.expire_all()
    assert (session.get(SourceCheck, old).status, session.get(SourceCheck, old).error) == ("failed", "interrupted")
    assert session.get(SourceCheck, recent).status == "running"
    assert session.scalars(select(AllergenCheck.status)).one() == "running"


# -- flagged ----------------------------------------------------------------------------------


def test_flagged_when_a_claimed_source_hits_an_allergen_not_on_our_page(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    result = dict(product.result)
    allergens = dict(result["allergens"])
    allergens["results"] = [
        {**r, "state": "not_found"} if r["key"] == "wheat" else r for r in allergens["results"]
    ]
    product.result = {**result, "allergens": allergens}
    session.commit()

    def run(source):
        check_id, _ = start_check(session, get_settings(), product, malto, "h", NOW)
        run_check(check_id, lambda f, s: outcome(SourceClaim(malto, source, "q", "https://u.example", "t")))
        session.expire_all()
        return session.get(SourceCheck, check_id)

    corn = run("corn")
    assert corn.flagged is False  # corn is may_contain on our page
    corn.status = "failed"  # maltodextrin is open again
    session.commit()
    assert run("wheat").flagged is True


def test_flagged_when_the_label_states_a_different_source(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")

    def run(claimed):
        check_id, _ = start_check(session, get_settings(), product, malto, "h", NOW)

        def agent(facts, scope):  # the label is re-read while the check runs: it now says corn
            make(session, deps, text="maltodextrin (corn), modified starch (corn), sugar, salt")
            return outcome(SourceClaim(malto, claimed, "q", "https://u.example", "t"))

        run_check(check_id, agent)
        session.expire_all()
        check = session.get(SourceCheck, check_id)
        make(session, deps)  # back to an unstated label for the next run
        check.status = "failed"  # maltodextrin is open again
        session.commit()
        return check

    assert run("corn").flagged is False
    assert run("wheat").flagged is True


# -- latest finished check per ingredient -----------------------------------------------------


def test_latest_checks_per_ingredient(session, deps):
    make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    every = done_check(session, None, NOW - timedelta(days=3))
    single = done_check(session, malto, NOW - timedelta(days=1))
    session.add(SourceCheck(barcode=CODE, scope=sugar, status="failed", client_hash="h", created_at=NOW))
    session.add(SourceCheck(barcode=CODE, scope=None, status="running", client_hash="h", created_at=NOW))
    done_check(session, None, NOW, code="0000000000009")  # another product's check
    done_check(session, malto, NOW, code="0000000000008")
    session.commit()
    latest = latest_checks(session, CODE, [malto, sugar])
    assert {k: v.id for k, v in latest.items()} == {malto: single.id, sugar: every.id}
    assert latest_checks(session, "0000000000008", [malto, sugar]).keys() == {malto}  # sugar never covered
    assert latest_checks(session, CODE, []) == {}


# -- source lines -----------------------------------------------------------------------------


def test_lines_label_and_open(session, deps):
    product, result = make(session, deps)
    malto, starch, sugar = iid(session, "maltodextrin"), iid(session, "modified starch"), iid(session, "sugar")
    lines = source_lines(session, product, result, NOW)
    assert list(lines) == [malto, starch, sugar]  # salt is not eligible
    label = lines[starch]
    assert (label.state, label.label_name, label.sources, label.claims, label.checked_on) == (
        "label", "modified starch", ("corn",), (), None)
    assert (lines[malto].state, lines[malto].sources, lines[malto].check_running_id) == ("open", tuple(STARCHES), None)


def test_lines_running_check(session, deps):
    product, result = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    check_id, _ = start_check(session, get_settings(), product, malto, "h", NOW)
    lines = source_lines(session, product, result, NOW)
    assert lines[malto].check_running_id == check_id and lines[malto].state == "open"
    assert lines[sugar].check_running_id is None


def test_lines_checked_none(session, deps):
    product, result = make(session, deps)
    malto = iid(session, "maltodextrin")
    done_check(session, None, NOW - timedelta(days=2))
    line = source_lines(session, product, result, NOW)[malto]
    assert (line.state, line.sources, line.claims, line.checked_on) == (
        "checked_none", tuple(STARCHES), (), (NOW - timedelta(days=2)).date())


def test_lines_checked_none_reopens_after_the_reuse_window_but_web_stays(session, deps):
    product, result = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    check = done_check(session, None, NOW - timedelta(days=2))
    web_claim(session, check, sugar, "cane")
    assert source_lines(session, product, result, NOW + timedelta(days=27))[malto].state == "checked_none"
    lines = source_lines(session, product, result, NOW + timedelta(days=29))
    assert (lines[malto].state, lines[malto].checked_on, lines[malto].sources) == ("open", None, tuple(STARCHES))
    assert (lines[sugar].state, lines[sugar].sources) == ("web", ("cane",))


def test_lines_web_claims_and_review(session, deps):
    product, result = make(session, deps)
    malto = iid(session, "maltodextrin")
    check = done_check(session, None, NOW - timedelta(days=1))
    corn = web_claim(session, check, malto, "corn")
    corn2 = web_claim(session, check, malto, "corn")
    wrong = web_claim(session, check, malto, "wheat", status="rejected")
    line = source_lines(session, product, result, NOW)[malto]
    assert (line.state, line.sources, line.reviewed) == ("web", ("corn",), False)
    assert [c.id for c in line.claims] == [corn.id, corn2.id] and wrong.id not in [c.id for c in line.claims]
    assert line.checked_on == (NOW - timedelta(days=1)).date()
    approve_all(session, check.id, NOW)
    assert source_lines(session, product, result, NOW)[malto].reviewed is True


def test_lines_closed_while_all_claims_rejected_in_the_reuse_window(session, deps):
    product, result = make(session, deps)
    malto = iid(session, "maltodextrin")
    check = done_check(session, None, NOW - timedelta(days=5))
    web_claim(session, check, malto, "wheat", status="rejected")
    line = source_lines(session, product, result, NOW)[malto]
    assert (line.state, line.sources, line.claims) == ("closed", tuple(STARCHES), ())
    assert source_lines(session, product, result, NOW + timedelta(days=30))[malto].state == "open"


def test_newer_check_hides_older_claims(session, deps):
    product, result = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    old = done_check(session, None, NOW - timedelta(days=10))
    web_claim(session, old, malto, "corn")
    web_claim(session, old, sugar, "cane")
    done_check(session, malto, NOW - timedelta(days=1))  # found nothing for maltodextrin
    lines = source_lines(session, product, result, NOW)
    assert lines[malto].state == "checked_none" and lines[malto].claims == ()
    assert (lines[sugar].state, lines[sugar].sources) == ("web", ("cane",))  # the newer one didn't cover sugar


def test_label_hides_web_claims(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    web_claim(session, done_check(session, None, NOW - timedelta(days=1)), malto, "wheat")
    product, result = make(session, deps, text="maltodextrin (corn), sugar")
    line = source_lines(session, product, result, NOW)[malto]
    assert (line.state, line.sources, line.claims) == ("label", ("corn",), ())


def test_ingredient_listed_twice_gives_one_line(session, deps):
    product, result = make(session, deps, text="modified starch (corn and/or wheat), salt, modified starch (corn)")
    starch = iid(session, "modified starch")
    assert len(session.scalars(select(ProductIngredientSource).where(
        ProductIngredientSource.ingredient_id == starch)).all()) == 3  # the label rows repeat
    lines = source_lines(session, product, result, NOW)
    assert list(lines) == [starch] and lines[starch].sources == ("corn", "wheat")


def test_claims_for_an_ingredient_no_longer_listed_are_not_shown(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    web_claim(session, done_check(session, None, NOW - timedelta(days=1)), malto, "corn")
    product, result = make(session, deps, text="sugar, salt")  # re-read: no maltodextrin now
    lines = source_lines(session, product, result, NOW)
    assert malto not in lines and list(lines) == [iid(session, "sugar")]
    # an older result passed in still decides which lines exist
    older = replace(result, items=[])
    assert source_lines(session, product, older, NOW) == {}


# -- review -----------------------------------------------------------------------------------


def test_approve_and_reject_claims(session, deps):
    make(session, deps)
    malto = iid(session, "maltodextrin")
    check = done_check(session)
    a, b = web_claim(session, check, malto, "corn"), web_claim(session, check, malto, "wheat")
    approve_claim(session, a.id, NOW)
    reject_claim(session, b.id, "  wrong product  ", NOW)
    session.expire_all()
    a, b = session.get(ProductIngredientSource, a.id), session.get(ProductIngredientSource, b.id)
    assert (a.status, a.reviewed_at) == ("reviewed", NOW)
    assert (b.status, b.reviewed_at, b.review_note) == ("rejected", NOW, "wrong product")
    for act in (lambda: reject_claim(session, a.id, None, NOW), lambda: approve_claim(session, b.id, NOW),
                lambda: approve_claim(session, 424242, NOW)):
        with pytest.raises(CheckRefused) as e:
            act()
        assert e.value.reason == "already_reviewed"


def test_label_claims_cannot_be_reviewed(session, deps):
    make(session, deps)
    label = session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "label")).first()
    with pytest.raises(CheckRefused):
        approve_claim(session, label.id, NOW)


def test_approve_all_reviews_only_unreviewed_claims_of_that_check(session, deps):
    make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    check, other = done_check(session), done_check(session, malto)
    web_claim(session, check, malto, "corn")
    web_claim(session, check, sugar, "cane")
    rejected = web_claim(session, check, sugar, "beet", status="rejected")
    elsewhere = web_claim(session, other, malto, "wheat")
    assert approve_all(session, check.id, NOW) == 2
    session.expire_all()
    assert [c.status for c in claims_of(session, check.id)] == ["reviewed", "reviewed", "rejected"]
    assert session.get(ProductIngredientSource, rejected.id).reviewed_at is None
    assert session.get(ProductIngredientSource, elsewhere.id).status == "unreviewed"
    assert approve_all(session, check.id, NOW) == 0


# -- fix round 1: tracing, a later label disagreement, only listed sources stored --------------


def test_run_check_is_traced_without_page_text(monkeypatch, session, deps):
    from test_tracing import LS_VARS, FakeLangSmith, all_runs_json, turn_on

    from ingredientsbuddy import tracing

    for var in LS_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tracing, "_client", None)
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    check_id, _ = start_check(session, get_settings(), product, None, "h", NOW)
    run_check(check_id, lambda f, s: outcome(SourceClaim(malto, "corn", "SECRET-QUOTE", "https://u.example", "t")))
    tracing.client().flush()
    run = next(r for r in fake.created if r["name"] == "source check")
    assert run["inputs"] == {"check_id": check_id}
    text = all_runs_json(fake)
    assert '"claims": 1' in text and '"outcome": "done"' in text and '"searches": 2' in text
    assert "SECRET-QUOTE" not in text and "Snack" not in text


def test_only_in_scope_claims_with_listed_sources_are_stored(session, deps):
    product, _ = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    check_id, _ = start_check(session, get_settings(), product, malto, "h", NOW)
    run_check(check_id, lambda f, s: outcome(
        SourceClaim(sugar, "cane", "q", "https://u.example", "t"),  # outside the scope
        SourceClaim(malto, "rice", "q", "https://u.example", "t"),  # not one of maltodextrin's sources
        SourceClaim(malto, "corn", "q", "https://u.example", "t"),
    ))
    assert [(c.ingredient_id, c.source_material) for c in claims_of(session, check_id)] == [(malto, "corn")]


def test_label_later_stating_a_different_source_flags_the_latest_check(session, deps):
    product, _ = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    old = done_check(session, None, NOW - timedelta(days=9))
    web_claim(session, old, malto, "potato")  # not the latest check for maltodextrin: never flagged
    latest = done_check(session, malto, NOW - timedelta(days=2))
    web_claim(session, latest, malto, "wheat")
    agree = done_check(session, sugar, NOW - timedelta(days=2))
    web_claim(session, agree, sugar, "cane")
    web_claim(session, agree, sugar, "beet", status="rejected")  # rejected claims don't count
    build_result(session, deps, replace_text(session, product, "maltodextrin (corn), sugar (cane), salt"), save=False)
    session.expire_all()
    assert not any(c.flagged for c in session.scalars(select(SourceCheck)))  # an unsaved build flags nothing
    make(session, deps, text="maltodextrin (corn), sugar (cane), salt")
    session.expire_all()
    flags = {c.id: c.flagged for c in session.scalars(select(SourceCheck))}
    assert flags == {old.id: False, latest.id: True, agree.id: False}
    make(session, deps)  # the label stops stating a source: a flag is never cleared
    session.expire_all()
    assert session.get(SourceCheck, latest.id).flagged is True


def replace_text(session, product, text):
    product.ingredients_text = text
    session.commit()
    return product


# -- fix round 2: a check records what it asked about; "all" covers only open lines -------------

THREE = "maltodextrin, modified starch, sugar, salt"


def scope_of(session, check_id, *claims):
    seen = {}

    def agent(facts, scope):
        seen["scope"] = [x.ingredient_id for x in scope]
        return outcome(*claims)

    run_check(check_id, agent)
    session.expire_all()
    return seen.get("scope")


def test_all_check_does_not_re_ask_a_closed_ingredient(session, deps):
    product, result = make(session, deps, text=THREE)
    malto, starch, sugar = iid(session, "maltodextrin"), iid(session, "modified starch"), iid(session, "sugar")
    single, _ = start_check(session, get_settings(), product, malto, "h", NOW)
    scope_of(session, single, SourceClaim(malto, "wheat", "q", "https://u.example", "t"))
    reject_claim(session, claims_of(session, single)[0].id, "wrong product", NOW)
    assert source_lines(session, product, result, NOW)[malto].state == "closed"
    every, new = start_check(session, get_settings(), product, None, "h", NOW)
    assert new
    assert scope_of(session, every, SourceClaim(sugar, "cane", "q", "https://u.example", "t")) == [starch, sugar]
    assert session.get(SourceCheck, every).covered == [starch, sugar]
    lines = source_lines(session, product, result, NOW)
    assert (lines[malto].state, lines[starch].state, lines[sugar].state) == ("closed", "checked_none", "web")


def test_all_check_does_not_re_ask_a_checked_none_ingredient(session, deps):
    product, _ = make(session, deps, text=THREE)
    malto, starch, sugar = iid(session, "maltodextrin"), iid(session, "modified starch"), iid(session, "sugar")
    single, _ = start_check(session, get_settings(), product, malto, "h", NOW)
    assert scope_of(session, single) == [malto]
    every, _ = start_check(session, get_settings(), product, None, "h", NOW)
    assert scope_of(session, every) == [starch, sugar]


def test_ingredient_open_after_an_all_check_is_open_not_checked_none(session, deps):
    product, _ = make(session, deps, text="maltodextrin (corn), sugar, salt")
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    every, _ = start_check(session, get_settings(), product, None, "h", NOW)
    assert scope_of(session, every) == [sugar]
    product, result = make(session, deps, text="maltodextrin, sugar, salt")  # the label stops saying corn
    lines = source_lines(session, product, result, NOW)
    assert (lines[malto].state, lines[sugar].state) == ("open", "checked_none")
    assert latest_checks(session, CODE, [malto, sugar]).keys() == {sugar}


def test_rows_without_covered_use_the_old_rule(session, deps):
    product, result = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    single = done_check(session, malto, NOW - timedelta(days=3))
    lines = source_lines(session, product, result, NOW)
    assert (lines[malto].state, lines[sugar].state) == ("checked_none", "open")
    every = done_check(session, None, NOW - timedelta(days=1))
    assert {k: v.id for k, v in latest_checks(session, CODE, [malto, sugar]).items()} == {
        malto: every.id, sugar: every.id}
    assert single.covered is None and every.covered is None


def test_a_failed_early_check_records_an_empty_cover(session, deps):
    product, _ = make(session, deps)
    malto = iid(session, "maltodextrin")
    check_id, _ = start_check(session, get_settings(), product, malto, "h", NOW)
    make(session, deps, text="maltodextrin (corn), sugar, salt")  # stated before the run starts
    assert scope_of(session, check_id) is None
    check = session.get(SourceCheck, check_id)
    assert (check.status, check.error, check.covered) == ("failed", "nothing_open", [])


def test_single_request_for_a_line_that_is_not_open_reuses_its_check(session, deps):
    product, _ = make(session, deps)
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")
    old = done_check(session, None, NOW - timedelta(days=40), covered=[malto, sugar])  # outside the window
    web_claim(session, old, malto, "corn")  # a web line is never re-checked, whatever its age
    assert start_check(session, get_settings(), product, malto, "h", NOW) == (old.id, False)
    assert session.scalars(select(SourceCheck.id)).all() == [old.id]


def test_single_request_joins_a_running_all_check_that_covers_it(session, deps):
    product, _ = make(session, deps)
    every, _ = start_check(session, get_settings(), product, None, "h", NOW)
    assert start_check(session, get_settings(), product, iid(session, "sugar"), "h2", NOW) == (every, False)
