"""'Score it anyway': a shopper sees a not-food product scored now; the owner approves it for everyone."""

import re

import pytest
from sqlalchemy import select
from test_admin_submissions import admin, basic, csrf_of  # noqa: F401  (fixtures)
from test_scan import BREAD, NOW
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Product, ProductIngredient, ScoreRequest
from ingredientsbuddy.scan import is_not_food
from ingredientsbuddy.score_requests import (
    RequestRefused,
    approve_request,
    open_request,
    reject_request,
    request_scoring,
)

NOT_FOOD = "This doesn't look like a food for people"
BANNER = "Shown at your request"


def petfood(off):  # noqa: F811
    off.patches[BREAD] = {"product_type": "petfood"}


def ask(client, code=BREAD, note="it's a protein bar"):
    client.get(f"/p/{code}")  # a shopper sees the Not scored page first
    return client.post(f"/p/{code}/score-anyway", data={"note": note}, follow_redirects=False)


def text(r):
    return r.text.replace("&#39;", "'")


# -- the module -------------------------------------------------------------------------------


def test_override_makes_a_not_food_product_food():
    p = Product(barcode=BREAD, product_type="petfood", off_categories=["en:dietary-supplements"])
    assert is_not_food(p)
    p.food_override = True
    assert not is_not_food(p)


def test_one_open_request_per_barcode(session):
    session.add(Product(barcode=BREAD, product_type="petfood"))
    session.commit()
    first = request_scoring(session, BREAD, "a bar", "h1", NOW)
    second = request_scoring(session, BREAD, "another note", "h2", NOW)
    assert first.id == second.id and second.note == "a bar"
    assert open_request(session, BREAD).id == first.id


def test_request_refused_for_food_and_unknown_products(session):
    session.add(Product(barcode=BREAD, off_categories=["en:breads"]))
    session.commit()
    with pytest.raises(RequestRefused):
        request_scoring(session, BREAD, "", "h", NOW)
    with pytest.raises(RequestRefused):
        request_scoring(session, "0011111111114", "", "h", NOW)


def test_note_is_capped(session):
    session.add(Product(barcode=BREAD, product_type="petfood"))
    session.commit()
    assert len(request_scoring(session, BREAD, "x" * 1000, "h", NOW).note) == 300


def test_approve_sets_override_and_reject_does_not(session):
    session.add(Product(barcode=BREAD, product_type="petfood"))
    session.commit()
    req = request_scoring(session, BREAD, "", "h", NOW)
    reject_request(session, req.id, "it is dog food", NOW)
    assert session.get(Product, BREAD).food_override is False
    assert session.get(ScoreRequest, req.id).status == "rejected"
    assert open_request(session, BREAD) is None
    req = request_scoring(session, BREAD, "", "h", NOW)  # a new one may be opened after a rejection
    approve_request(session, req.id, NOW)
    assert session.get(Product, BREAD).food_override is True
    assert session.get(ScoreRequest, req.id).status == "approved"
    with pytest.raises(RequestRefused):  # already reviewed
        approve_request(session, req.id, NOW)


# -- the shopper ------------------------------------------------------------------------------


def test_not_food_page_offers_the_button(off, make_client):  # noqa: F811
    petfood(off)
    html = text(make_client().get(f"/p/{BREAD}"))
    assert NOT_FOOD in html and f'action="/p/{BREAD}/score-anyway"' in html


def test_other_not_scored_pages_have_no_button(off, make_client):  # noqa: F811
    assert "score-anyway" not in make_client().get("/p/0000000000017").text


def test_score_it_anyway_shows_a_score_but_saves_nothing(session, off, make_client):  # noqa: F811
    petfood(off)
    client = make_client()
    client.get(f"/p/{BREAD}")
    r = ask(client)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}?anyway=1"
    html = text(client.get(r.headers["location"]))
    assert BANNER in html and "SAS 2" in html
    session.expire_all()
    product = session.get(Product, BREAD)
    assert product.result is None and product.food_override is False
    assert session.scalars(select(ProductIngredient)).all() == []
    req = session.scalars(select(ScoreRequest)).one()
    assert (req.status, req.note) == ("pending", "it's a protein bar") and req.client_hash
    assert NOT_FOOD in text(client.get(f"/p/{BREAD}"))  # everyone else still sees Not scored
    assert BREAD not in client.get("/recent").text


def test_anyway_without_an_open_request_is_not_scored(off, make_client):  # noqa: F811
    petfood(off)
    html = text(make_client().get(f"/p/{BREAD}?anyway=1"))
    assert NOT_FOOD in html and BANNER not in html


def test_asking_for_a_food_product_just_shows_it(session, make_client):  # noqa: F811
    r = ask(make_client())
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}"
    assert session.scalars(select(ScoreRequest)).all() == []


def test_bad_barcode_is_refused(make_client):  # noqa: F811
    r = ask(make_client(), code="nope")
    assert r.status_code == 303 and r.headers["location"] == "/p/nope"


def test_requests_are_rate_limited(session, off, make_client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("IB_SCORE_REQUESTS_PER_DAY", "1")
    get_settings.cache_clear()
    petfood(off)
    client = make_client()
    assert ask(client).status_code == 303
    assert ask(client).status_code == 429


# -- the owner --------------------------------------------------------------------------------


def _open(session, off, make_client):  # noqa: F811
    petfood(off)
    ask(make_client())
    return session.scalars(select(ScoreRequest)).one()


def test_admin_requires_password(make_client):  # noqa: F811
    assert make_client().get("/admin/score-requests").status_code == 401


def test_admin_lists_requests_and_nav_links_them(session, off, make_client, admin):  # noqa: F811
    req = _open(session, off, make_client)
    html = text(admin.get("/admin/score-requests"))
    assert BREAD in html and "it's a protein bar" in html and "pending" in html
    assert f'name="request_id" value="{req.id}"' in html
    assert 'href="/admin/score-requests"' in admin.get("/admin").text


def test_admin_approve_scores_it_for_everyone(session, off, make_client, admin):  # noqa: F811
    req = _open(session, off, make_client)
    csrf = csrf_of(admin.get("/admin/score-requests").text)
    r = admin.post(
        "/admin/score-requests",
        data={"csrf": csrf, "request_id": req.id, "action": "approve"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    html = text(make_client().get(f"/p/{BREAD}"))
    assert "SAS 2" in html and BANNER not in html
    session.expire_all()
    assert session.get(Product, BREAD).result is not None


def test_admin_reject_keeps_it_not_scored(session, off, make_client, admin):  # noqa: F811
    req = _open(session, off, make_client)
    csrf = csrf_of(admin.get("/admin/score-requests").text)
    admin.post(
        "/admin/score-requests",
        data={"csrf": csrf, "request_id": req.id, "action": "reject"},
    )
    session.expire_all()
    assert session.get(ScoreRequest, req.id).status == "rejected"
    assert NOT_FOOD in text(make_client().get(f"/p/{BREAD}"))


def test_admin_action_needs_csrf(session, off, make_client, admin):  # noqa: F811
    req = _open(session, off, make_client)
    r = admin.post("/admin/score-requests", data={"csrf": "x", "request_id": req.id, "action": "approve"})
    assert r.status_code == 403


def test_admin_page_escapes_the_note(session, off, make_client, admin):  # noqa: F811
    petfood(off)
    ask(make_client(), note="<script>alert(1)</script>")
    assert "<script>alert(1)</script>" not in admin.get("/admin/score-requests").text
    assert re.search(r"&lt;script&gt;", admin.get("/admin/score-requests").text)
