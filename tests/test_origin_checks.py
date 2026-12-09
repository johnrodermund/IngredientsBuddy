"""The origin web check as a service: what it asks about, start (reuse, limits, own budget), background
run, which claims count, re-checks and the flag rule."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fakes import FakeBudget, FakeEmbedder, FakeLLM
from sqlalchemy import select

from ingredientsbuddy.allergen_check import CheckFailed
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.models import (
    Ingredient,
    OriginCheck,
    Product,
    ProductOriginClaim,
    SourceCheck,
)
from ingredientsbuddy.origin_check import OriginClaim, OriginOutcome, Subject
from ingredientsbuddy.origin_checks import (
    CheckRefused,
    fail_stale,
    is_finding,
    is_web_url,
    latest_check,
    run_check,
    scope_for,
    shown_claims,
    start_check,
    state,
)
from ingredientsbuddy.scan import ScanDeps, build_result
from ingredientsbuddy.scoring.engine import load_rules
from ingredientsbuddy.scoring.nova import load_nova_markers
from ingredientsbuddy.source_checks import stored_result

CODE = "0743659188728"
NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
LABEL = "oats, sugar, water, cocoa, salt"
URL = "https://brandx.example/faq"


@pytest.fixture(autouse=True)
def checks_on(monkeypatch):
    """Origin checks are off by default (0 a day): every test here turns them on."""
    monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_DAY", "30")
    get_settings.cache_clear()


@pytest.fixture
def deps():
    settings = get_settings()
    embedder, llm = FakeEmbedder(), FakeLLM()
    return ScanDeps(
        off=None,  # type: ignore[arg-type]  # build_result never fetches
        kb_factory=lambda s: KnowledgeBase(s, embedder, llm, FakeBudget(), settings),
        rules=load_rules(),
        markers=load_nova_markers(),
    )


def make(session, deps, code=CODE, text=LABEL, made=None, origins=None) -> Product:
    product = session.get(Product, code)
    if product is None:
        product = Product(barcode=code, name="Snack", brand="Brandx")
        session.add(product)
    product.ingredients_text = text
    product.manufacturing_places, product.origins = made, origins
    session.commit()
    build_result(session, deps, product)
    return product


def iid(session, name) -> int:
    return session.scalars(select(Ingredient.id).where(Ingredient.canonical_name == name)).one()


def outcome(*claims, cost=0.04, searches=2):
    return OriginOutcome(list(claims), "Brandx says Canada.", "claude-haiku-5-5", searches, cost)


def grown(ingredient_id, place_text="Canada", place_key="ca", quote="Our oats are grown in Canada."):
    return OriginClaim(ingredient_id, "grown", place_text, place_key, quote, URL, "Brandx FAQ")


def made_in(place_text="Italy", place_key="it", quote="Made in Italy."):
    return OriginClaim(None, "made", place_text, place_key, quote, URL, "Brandx FAQ")


def done_check(session, when=NOW, code=CODE) -> OriginCheck:
    check = OriginCheck(barcode=code, status="done", client_hash="h", created_at=when, finished_at=when)
    session.add(check)
    session.commit()
    return check


def claim_row(session, check, status="unreviewed", ingredient_id=None, label_name=None) -> ProductOriginClaim:
    row = ProductOriginClaim(
        barcode=check.barcode, ingredient_id=ingredient_id, label_name=label_name, kind="made",
        place_text="Italy", place_key="it", quote="Made in Italy.", url=URL, title="Brandx",
        status=status, check_id=check.id, created_at=check.created_at,
    )
    session.add(row)
    session.commit()
    return row


def claims_of(session, check_id):
    return session.scalars(
        select(ProductOriginClaim).where(ProductOriginClaim.check_id == check_id).order_by(ProductOriginClaim.id)
    ).all()


def run(session, product, *claims) -> OriginCheck:
    check_id, _ = start_check(session, get_settings(), product, "h", NOW)
    run_check(check_id, lambda facts, scope: outcome(*claims))
    session.expire_all()
    return session.get(OriginCheck, check_id)


# -- scope ------------------------------------------------------------------------------------


def test_scope_skips_water_and_salt_and_caps_at_eight(session, deps):
    names = [f"ingredient {n}" for n in range(1, 11)]
    label = ", ".join(["water", names[0], "salt", names[0], *names[1:]])
    product = make(session, deps, text=label)
    scope = scope_for(stored_result(product))
    assert scope[0] == Subject(0, "")
    assert [s.label_name for s in scope[1:]] == names[:8]
    assert [s.ingredient_id for s in scope[1:]] == [iid(session, n) for n in names[:8]]


# -- start: join, limits ----------------------------------------------------------------------


def test_start_creates_running_row_and_joins_second_request(session, deps):
    product = make(session, deps)
    check_id, new = start_check(session, get_settings(), product, "h", NOW)
    check = session.get(OriginCheck, check_id)
    assert new and (check.status, check.client_hash, check.barcode, check.created_at) == ("running", "h", CODE, NOW)
    assert check.model == get_settings().origin_check_model
    assert start_check(session, get_settings(), product, "other", NOW) == (check_id, False)
    assert state(session, product, NOW, 30) == "running"


def test_start_refuses_unknown_product_and_no_result(session):
    with pytest.raises(CheckRefused) as e:
        start_check(session, get_settings(), None, "h", NOW)
    assert e.value.reason == "unknown_product"
    bare = Product(barcode="0000000000003", name="Bare")
    session.add(bare)
    session.commit()
    with pytest.raises(CheckRefused) as e:
        start_check(session, get_settings(), bare, "h", NOW)
    assert e.value.reason == "bad_scope"


def test_limits_use_origin_settings_only(session, deps, monkeypatch):
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_CLIENT_PER_DAY", "1")
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_DAY", "1")
    monkeypatch.setenv("IB_SOURCE_CHECK_DAILY_USD", "0.01")
    monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_DAY", "30")
    get_settings.cache_clear()
    settings = get_settings()
    products = [make(session, deps, code=f"000000000000{n}") for n in range(1, 6)]
    for _ in range(3):  # source checks at (past) their limits and budget don't refuse an origin check
        session.add(SourceCheck(barcode=CODE, status="done", client_hash="a", created_at=NOW, cost_usd=Decimal(5)))
    session.commit()
    for p in products[:3]:
        check_id, new = start_check(session, settings, p, "a", NOW)
        assert new
        session.get(OriginCheck, check_id).status = "failed"
        session.get(OriginCheck, check_id).cost_usd = Decimal("0.01")  # a paid failure still counts
        session.commit()
    with pytest.raises(CheckRefused) as e:  # origin per-client limit 3: the 4th is refused
        start_check(session, settings, products[3], "a", NOW)
    assert e.value.reason == "client_limit"
    assert start_check(session, settings, products[3], "b", NOW)[1]


def test_daily_limit_and_budget(session, deps, monkeypatch):
    monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_DAY", "1")
    get_settings.cache_clear()
    first, second = make(session, deps), make(session, deps, code="0000000000002")
    start_check(session, get_settings(), first, "a", NOW)
    with pytest.raises(CheckRefused) as e:
        start_check(session, get_settings(), second, "b", NOW)
    assert e.value.reason == "daily_limit"
    monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_DAY", "30")
    monkeypatch.setenv("IB_ORIGIN_CHECK_DAILY_USD", "0.10")
    get_settings.cache_clear()
    session.execute(OriginCheck.__table__.update().values(cost_usd=Decimal("0.10")))
    session.commit()
    with pytest.raises(CheckRefused) as e:
        start_check(session, get_settings(), second, "b", NOW)
    assert e.value.reason == "budget"


# -- running ----------------------------------------------------------------------------------


def test_run_stores_unreviewed_claims(session, deps):
    product = make(session, deps)
    oats = iid(session, "oats")
    check_id, _ = start_check(session, get_settings(), product, "h", NOW)
    seen = {}

    def agent(facts, scope):
        seen.update(facts=facts, scope=scope)
        return outcome(grown(oats), made_in())

    run_check(check_id, agent)
    session.expire_all()
    check = session.get(OriginCheck, check_id)
    assert (check.status, check.flagged, check.searches, check.cost_usd) == ("done", False, 2, Decimal("0.04"))
    assert check.finished_at is not None and check.error is None
    assert seen["scope"] == [Subject(0, ""), Subject(oats, "oats"), Subject(iid(session, "sugar"), "sugar"),
                             Subject(iid(session, "cocoa"), "cocoa")]
    assert (seen["facts"].barcode, seen["facts"].name, seen["facts"].brand) == (CODE, "Snack", "Brandx")
    first, second = claims_of(session, check_id)
    assert (first.ingredient_id, first.label_name, first.kind, first.place_text, first.place_key) == (
        oats, "oats", "grown", "Canada", "ca")
    assert (first.quote, first.url, first.title, first.status, first.barcode) == (
        "Our oats are grown in Canada.", URL, "Brandx FAQ", "unreviewed", CODE)
    assert (second.ingredient_id, second.label_name, second.kind, second.place_key, second.status) == (
        None, None, "made", "it", "unreviewed")
    assert latest_check(session, CODE) == check
    assert [c.id for c in shown_claims(session, CODE)] == [first.id, second.id]
    assert state(session, product, NOW, 30) == "claims"


def test_run_drops_out_of_scope_claims(session, deps):
    product = make(session, deps)
    salt, oats = iid(session, "salt"), iid(session, "oats")
    product_grown = OriginClaim(None, "grown", "Canada", "ca", "Grown in Canada.", URL, "Brandx")
    too_long = grown(oats, place_text="x" * 81, place_key=None)
    check = run(session, product, grown(salt, quote="Salt from Canada."), grown(999999), product_grown, too_long,
                grown(oats))
    assert [c.ingredient_id for c in claims_of(session, check.id)] == [oats]


def test_is_finding():
    from ingredientsbuddy import origins

    assert is_finding(made_in())
    assert not is_finding(OriginClaim(None, "made", "Italy", "it", "", URL, "t"))
    for url in ("", "ftp://brandx.example/x", "javascript:alert(1)", "http://[bad", "brandx.example"):
        assert not is_finding(OriginClaim(None, "made", "Italy", "it", "Made in Italy.", url, "t")), url
    assert origins.is_web_url is is_web_url


def test_run_with_no_finding_stores_nothing_and_does_not_lock(session, deps):
    product = make(session, deps)
    no_link = OriginClaim(None, "made", "Italy", "it", "Made in Italy.", "", "Brandx")
    no_quote = OriginClaim(None, "made", "Italy", "it", "", URL, "Brandx")
    check = run(session, product, no_link, no_quote)
    assert check.status == "done" and claims_of(session, check.id) == []
    assert state(session, product, NOW, 30) == "checked_none"
    assert state(session, product, NOW + timedelta(days=31), 30) == "open"


def test_stored_claim_without_a_link_is_not_shown_and_does_not_lock(session, deps):
    product = make(session, deps)
    check = done_check(session, when=NOW - timedelta(days=40))
    row = claim_row(session, check, status="reviewed")
    row.url = "ftp://brandx.example/faq"
    session.commit()
    assert shown_claims(session, CODE) == []
    assert state(session, product, NOW, 30) == "open"


def test_failed_agent_marks_failed_with_spend(session, deps):
    product = make(session, deps)
    check_id, _ = start_check(session, get_settings(), product, "h", NOW)

    def paid_then_broke(facts, scope):
        raise CheckFailed("structuring failed", cost_usd=0.03, searches=2)

    run_check(check_id, paid_then_broke)
    session.expire_all()
    check = session.get(OriginCheck, check_id)
    assert (check.status, check.error, check.cost_usd, check.searches) == ("failed", "CheckFailed", Decimal("0.03"), 2)
    assert claims_of(session, check_id) == []
    assert latest_check(session, CODE) is None and state(session, product, NOW, 30) == "open"


def test_store_failure_marks_failed_with_spend(session, deps, monkeypatch):
    from ingredientsbuddy import origin_checks

    product = make(session, deps)
    oats = iid(session, "oats")

    def broken_flagged(claims, made, origins):
        return True  # makes store() run its update first, so the rollback is exercised too

    class Boom(Exception):
        pass

    real_finish = origin_checks.finish

    def finish(table, check_id, tz, status, then=None, **values):
        if then is None:
            return real_finish(table, check_id, tz, status, **values)

        def failing(session):
            then(session)
            raise Boom("db said no")

        return real_finish(table, check_id, tz, status, then=failing, **values)

    monkeypatch.setattr(origin_checks, "flagged", broken_flagged)
    monkeypatch.setattr(origin_checks, "finish", finish)
    check = run(session, product, grown(oats))
    assert (check.status, check.cost_usd, check.searches) == ("failed", Decimal("0.04"), 2)
    assert check.error == "store failed: Boom" and check.finished_at is not None
    assert check.flagged is False  # rolled back with the claims
    assert claims_of(session, check.id) == []
    assert latest_check(session, CODE) is None and state(session, product, NOW, 30) == "open"


def test_stale_running_marked_failed(session, deps):
    product = make(session, deps)
    other = make(session, deps, code="0000000000002")
    old, _ = start_check(session, get_settings(), product, "h", NOW - timedelta(minutes=30))
    recent, _ = start_check(session, get_settings(), other, "h", NOW - timedelta(minutes=1))
    session.add(SourceCheck(barcode=CODE, status="running", client_hash="h", created_at=NOW - timedelta(hours=1)))
    session.commit()
    assert fail_stale(session, NOW) == 1  # origin checks only
    session.expire_all()
    assert (session.get(OriginCheck, old).status, session.get(OriginCheck, old).error) == ("failed", "interrupted")
    assert session.get(OriginCheck, recent).status == "running"
    assert session.scalars(select(SourceCheck.status)).one() == "running"


# -- which claims count, re-checks ------------------------------------------------------------


def test_reviewed_claim_blocks_recheck(session, deps):
    product = make(session, deps)
    old = NOW - timedelta(days=40)
    check = done_check(session, when=old)
    claim_row(session, check, status="reviewed")
    assert state(session, product, NOW, 30) == "claims"
    assert start_check(session, get_settings(), product, "h", NOW) == (check.id, False)
    assert session.scalars(select(OriginCheck.id)).all() == [check.id]


def test_checked_none_reopens_after_window(session, deps):
    product = make(session, deps)
    check = done_check(session)
    assert state(session, product, NOW + timedelta(days=10), 30) == "checked_none"
    assert start_check(session, get_settings(), product, "h", NOW + timedelta(days=10)) == (check.id, False)
    assert state(session, product, NOW + timedelta(days=31), 30) == "open"
    again, new = start_check(session, get_settings(), product, "h", NOW + timedelta(days=31))
    assert new and again != check.id


def test_all_rejected_closed_then_open(session, deps):
    product = make(session, deps)
    check = done_check(session)
    claim_row(session, check, status="rejected")
    assert shown_claims(session, CODE) == []
    assert state(session, product, NOW + timedelta(days=10), 30) == "closed"
    assert state(session, product, NOW + timedelta(days=31), 30) == "open"


def test_latest_finished_check_counts(session, deps):
    product = make(session, deps)
    older = done_check(session, when=NOW - timedelta(days=60))
    claim_row(session, older, status="reviewed")
    newer = done_check(session, when=NOW - timedelta(days=5))  # found nothing
    session.add(OriginCheck(barcode=CODE, status="failed", client_hash="h", created_at=NOW))
    session.commit()
    assert latest_check(session, CODE) == newer
    assert shown_claims(session, CODE) == []  # older claims are history
    assert state(session, product, NOW, 30) == "checked_none"


# -- flagged ----------------------------------------------------------------------------------


def test_flag_made_disagrees(session, deps):
    product = make(session, deps, made=["United States"])
    assert run(session, product, made_in()).flagged is True
    assert run(session, make(session, deps, code="0000000000002", made=["Texas, USA"]),
               made_in("Texas", "us-tx", "Made in Texas.")).flagged is False
    assert run(session, make(session, deps, code="0000000000003", made=[]), made_in()).flagged is False


def test_flag_grown_single_origin_only(session, deps):
    product = make(session, deps, origins=["en:united-states"])
    oats = iid(session, "oats")
    assert run(session, product, grown(oats, "Ghana", "gh", "Our oats are grown in Ghana.")).flagged is True
    two = make(session, deps, code="0000000000002", origins=["Italy", "India"])
    assert run(session, two, grown(oats, "Ghana", "gh", "Our oats are grown in Ghana.")).flagged is False
    same = make(session, deps, code="0000000000003", origins=["en:united-states"])
    assert run(session, same, grown(oats, "Iowa", "us-ia", "Our oats are grown in Iowa.")).flagged is False


def test_result_and_allergens_untouched(session, deps):
    product = make(session, deps, made=["United States"], origins=["Canada"])
    before = dict(product.result)
    run(session, product, grown(iid(session, "oats")), made_in())
    session.refresh(product)
    assert product.result == before
    assert (product.manufacturing_places, product.origins) == (["United States"], ["Canada"])
