"""Label submissions: saving, review state, refresh rules (Task 2 of the label-photo plan)."""

import json
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
import respx
from fakes import FakeBudget, FakeLLM
from sqlalchemy import func, select
from test_scan import DRAFTS, NOW, make_deps

from ingredientsbuddy.models import Ingredient, LabelSubmission, Product, WantedBarcode
from ingredientsbuddy.off import OffClient, normalize_barcode
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.products import get_product, recheck_wanted
from ingredientsbuddy.scan import run_scan
from ingredientsbuddy.submissions import (
    SavedFields,
    SubmissionRefused,
    is_unreviewed,
    save_submission,
)

FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://world.openfoodfacts.org/api/v2/product/{}.json"
NEW = "099999999990"  # scanned UPC-A; stored as EAN-13 0099999999990
BREAD = "0012345678905"


@pytest.fixture
def off_mock():
    with respx.mock(assert_all_called=False) as router:

        def register(barcode, fixture, **patch):
            route = router.get(URL.format(barcode))
            if fixture is None:
                route.mock(return_value=httpx.Response(404, json={"status": 0}))
                return route
            data = json.loads((FIXTURES / fixture).read_text())
            data["product"].update(patch)
            route.mock(return_value=httpx.Response(200, json=data))
            return route

        register.router = router
        yield register


@pytest.fixture
def off():
    return OffClient(get_settings())


def fields(**kw):
    base = dict(
        name="Plain Crackers",
        brand="Acme",
        size_text="8 oz",
        ingredients_text="wheat flour, water, salt",
        serving_size_g=30.0,
        nutriments={"sodium_100g": 0.5, "sodium_serving": 0.15},
        category_tag="en:crackers-appetizers",
    )
    base.update(kw)
    return SavedFields(**base)


def save(session, code=NEW, **kw):
    return save_submission(
        session,
        normalize_barcode(code),
        fields(**kw),
        read_json={"ingredients_text": "wheat flour, water, salt"},
        model="claude-haiku-5-5",
        cost_usd=0.0003,
        client_hash="h1",
        now=NOW,
    )


def want(session, barcode, reason="not_found"):
    session.add(WantedBarcode(barcode=barcode, reason=reason, first_seen=NOW, last_seen=NOW))
    session.commit()


def test_save_new_user_product(session):
    want(session, NEW)
    p = save(session)
    assert p.barcode == "0099999999990" and p.source == "user"
    assert p.ingredients_text == "wheat flour, water, salt"
    assert p.off_categories == ["en:crackers-appetizers"]
    assert float(p.serving_quantity) == 30.0
    assert p.product_type == "food" and p.result is None
    sub = session.scalars(select(LabelSubmission)).one()
    assert sub.status == "pending" and sub.barcode == "0099999999990"
    assert sub.client_hash == "h1" and sub.model == "claude-haiku-5-5"
    assert "ingredients_text" in sub.filled_fields and "name" in sub.filled_fields
    assert session.get(WantedBarcode, NEW) is not None  # kept: OFF and USDA keep being asked


def test_save_fills_off_product_without_ingredients(session, off, off_mock):
    off_mock(BREAD, "off_bread.json", ingredients_text_en="", ingredients_text="")
    assert get_product(session, off, BREAD, NOW).status == "no_ingredients"
    p = save(session, code=BREAD, name="Shopper Name", category_tag="en:crackers-appetizers")
    assert p.source == "off+user"
    assert p.name == "100% Whole Wheat Bread"  # OFF's fields kept
    assert p.off_categories[-1] == "en:sandwich-breads"
    assert p.nutriments["sodium_100g"] == 0.44  # OFF has nutrition: kept
    assert p.ingredients_text == "wheat flour, water, salt"
    sub = session.scalars(select(LabelSubmission)).one()
    assert sub.filled_fields == ["ingredients_text"]


def test_save_refuses_product_with_ingredients(session, off, off_mock):
    off_mock(BREAD, "off_bread.json")
    get_product(session, off, BREAD, NOW)
    want(session, BREAD)
    with pytest.raises(SubmissionRefused) as e:
        save(session, code=BREAD)
    assert e.value.reason == "has_ingredients"


def test_save_refuses_unwanted_barcode(session):
    with pytest.raises(SubmissionRefused) as e:
        save(session)
    assert e.value.reason == "not_wanted"
    assert session.scalar(select(func.count()).select_from(Product)) == 0


def test_save_refuses_second_pending(session):
    want(session, NEW)
    save(session)
    with pytest.raises(SubmissionRefused) as e:
        save(session)
    assert e.value.reason == "pending_exists"


def test_save_refuses_unread_words(session):
    want(session, NEW)
    with pytest.raises(SubmissionRefused) as e:
        save(session, ingredients_text="sugar, [?], salt")
    assert e.value.reason == "unreadable_words"


def test_is_unreviewed(session, off, off_mock):
    want(session, NEW)
    p = save(session)
    assert is_unreviewed(session, p)
    sub = session.scalars(select(LabelSubmission)).one()
    sub.status = "approved"
    session.commit()
    assert not is_unreviewed(session, p)
    off_mock(BREAD, "off_bread.json")
    assert not is_unreviewed(session, get_product(session, off, BREAD, NOW).product)


def test_unreviewed_product_scan_is_match_only(session, off, off_mock):
    want(session, NEW)
    save(session, ingredients_text="zzqx gum, water")
    llm = FakeLLM(DRAFTS)
    deps = make_deps(llm, FakeBudget())
    result = run_scan(session, deps, NEW, NOW)
    assert {i.info.status for i in result.items} == {"unchecked"}
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 0
    assert llm.calls == []


def test_refresh_keeps_user_data_when_off_still_empty(session, off, off_mock):
    off_mock(BREAD, "off_bread.json", ingredients_text_en="", ingredients_text="")
    get_product(session, off, BREAD, NOW - timedelta(days=100))
    save(session, code=BREAD)
    r = get_product(session, off, BREAD, NOW)
    assert r.product.ingredients_text == "wheat flour, water, salt"
    assert r.product.source == "off+user"
    assert recheck_wanted(session, off, NOW + timedelta(days=30)) == 0
    p = session.get(Product, BREAD)
    assert p.ingredients_text == "wheat flour, water, salt" and p.source == "off+user"
    assert session.get(WantedBarcode, BREAD) is not None


def test_refresh_supersedes_when_off_has_ingredients(session, off, off_mock):
    route = off_mock(BREAD, "off_bread.json", ingredients_text_en="", ingredients_text="")
    get_product(session, off, BREAD, NOW - timedelta(days=100))
    save(session, code=BREAD)
    data = json.loads((FIXTURES / "off_bread.json").read_text())
    route.mock(return_value=httpx.Response(200, json=data))
    r = get_product(session, off, BREAD, NOW)
    assert r.product.source == "off"
    assert r.product.ingredients_text.startswith("Whole wheat flour")
    assert session.scalars(select(LabelSubmission)).one().status == "superseded"


# --- final-review fixes: one pending submission per barcode ---


def test_database_allows_one_pending_submission_per_barcode(session):
    from sqlalchemy.exc import IntegrityError

    for _ in range(2):
        session.add(LabelSubmission(barcode="0099999999990", status="pending", client_hash="h", model="m"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()


def test_concurrent_save_refused_as_pending_exists(session, monkeypatch):
    """Two saves racing past the pending check: the second one is refused, not a 500."""
    from ingredientsbuddy import submissions

    session.add(LabelSubmission(barcode="0099999999990", status="pending", client_hash="h", model="m"))
    session.commit()
    monkeypatch.setattr(submissions, "_pending_id", lambda s, barcode: None)  # the race window
    want(session, NEW)
    with pytest.raises(SubmissionRefused) as exc:
        save(session)
    assert exc.value.reason == "pending_exists"
