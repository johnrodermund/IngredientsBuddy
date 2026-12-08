"""Admin review of origin web checks: the owner confirms or rejects each stored origin claim."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from test_admin import basic, token_of
from test_origin_check_web import (  # noqa: F401
    FAQ, QUOTE, REVIEWED, UNREVIEWED, origin_client, section, squash, start, text,
)
from test_scan import BREAD
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import Ingredient, OriginCheck, Product, ProductOriginClaim
from ingredientsbuddy.origin_checks import review_checks

PAGE = "/admin/origin-checks"
NOW = datetime.now(UTC)
EVIL = "<script>alert(1)</script>"


@pytest.fixture
def admin_client(origin_client):  # noqa: F811
    c = origin_client()
    c.headers.update(basic())
    return c


def only_check(session):
    session.expire_all()
    return session.scalars(select(OriginCheck)).one()


def claims_of(session, check_id):
    session.expire_all()
    return session.scalars(
        select(ProductOriginClaim).where(ProductOriginClaim.check_id == check_id).order_by(ProductOriginClaim.id)
    ).all()


def post(client, **data):
    """POST an action; the form token is read once (reviewed claims have no forms to read it from)."""
    if not hasattr(client, "csrf"):
        client.csrf = token_of(client.get(PAGE).text)
    data.setdefault("csrf", client.csrf)
    return client.post(PAGE, data=data, follow_redirects=False)


def add_check(session, quotes=(), place_text="Italy", **kw):
    """A stored origin check of BREAD (scanned already) with one "made" claim per quote."""
    fields = {"barcode": BREAD, "status": "done", "client_hash": "x", "created_at": NOW, "cost_usd": Decimal("0.01")}
    check = OriginCheck(**{**fields, **kw})
    session.add(check)
    session.flush()
    for q in quotes:
        session.add(ProductOriginClaim(
            barcode=BREAD, kind="made", place_text=place_text, place_key="it", quote=q, url=FAQ,
            title="Brandx FAQ", status="unreviewed", check_id=check.id, created_at=NOW,
        ))
    session.commit()
    return check.id


# -- auth, nav, CSRF ---------------------------------------------------------------------------


def test_requires_auth(origin_client):  # noqa: F811
    c = origin_client()
    assert c.get(PAGE).status_code == 401
    assert c.post(PAGE, data={"action": "approve", "claim_id": 1}).status_code == 401
    assert c.get(PAGE, headers=basic(password="nope")).status_code == 401


def test_nav_links_the_page(admin_client):
    for path in ("/admin", "/admin/source-checks", PAGE):
        html = admin_client.get(path).text
        assert f'<a href="{PAGE}">Origin checks</a>' in html


def test_bad_csrf_refused(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    for action, extra in (("approve", {"claim_id": claim_id}), ("reject", {"claim_id": claim_id}),
                          ("approve_all", {"check_id": check.id})):
        for token in ("x", ""):
            r = admin_client.post(PAGE, data={"csrf": token, "action": action, **extra})
            assert r.status_code == 403
    assert claims_of(session, check.id)[0].status == "unreviewed"


# -- the list ----------------------------------------------------------------------------------


def test_lists_claims_of_a_check(admin_client, session):
    start(admin_client)
    check = only_check(session)
    r = admin_client.get(PAGE)
    assert r.status_code == 200 and 'name="robots" content="noindex' in r.text
    html = squash(text(r))
    assert f'href="/p/{BREAD}"' in html
    assert "whole wheat flour" in html and "grown" in html and "Canada" in html
    assert QUOTE in html
    assert f'<a href="{FAQ}" rel="noopener nofollow">Brandx FAQ</a>' in html
    assert "unreviewed" in html and "$0.020" in html
    claim_id = claims_of(session, check.id)[0].id
    assert f'name="claim_id" value="{claim_id}"' in html
    assert f'name="check_id" value="{check.id}"' in html
    for action in ("approve", "reject", "approve_all"):
        assert f'name="action" value="{action}"' in html


def test_lists_flagged_first(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    day = timedelta(days=1)
    add_check(session, ["quote-old-flagged"], created_at=NOW - 3 * day, flagged=True)
    add_check(session, ["quote-older"], created_at=NOW - 2 * day)
    add_check(session, ["quote-newest"], created_at=NOW - day)
    add_check(session, status="failed", error="TimeoutError", created_at=NOW - 4 * day)
    add_check(session, ["quote-running"], status="running", created_at=NOW)
    html = squash(text(admin_client.get(PAGE)))
    order = [html.index(q) for q in ("quote-old-flagged", "quote-newest", "quote-older", "TimeoutError")]
    assert order == sorted(order)
    assert "flagged" in html and "quote-running" not in html
    got = [(r.check.flagged, r.unreviewed, len(r.claims)) for r in review_checks(session)]
    assert got == [(True, 1, 1), (False, 1, 1), (False, 1, 1), (False, 0, 0)]
    assert all(r.product is not None and r.product.barcode == BREAD for r in review_checks(session))


def test_page_escapes_quote_and_place(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    check_id = add_check(session, [EVIL], place_text="<b>Italy</b>")
    session.add_all([
        ProductOriginClaim(
            barcode=BREAD, kind="made", place_text="Spain", quote="q2", url="javascript:alert(1)",
            title="Bad link", status="unreviewed", check_id=check_id, created_at=NOW,
        ),
        ProductOriginClaim(
            barcode=BREAD, kind="made", place_text="France", quote="q3", url="http://[bad", title="Broken",
            status="unreviewed", check_id=check_id, created_at=NOW,
        ),
    ])
    product = session.get(Product, BREAD)
    product.name = f"Bread {EVIL}"
    session.commit()
    r = admin_client.get(PAGE)
    assert r.status_code == 200
    assert EVIL not in r.text and "<b>Italy</b>" not in r.text
    assert "&lt;script&gt;" in r.text and "&lt;b&gt;Italy&lt;/b&gt;" in r.text
    assert 'href="javascript:' not in r.text and 'href="http://[bad' not in r.text
    assert "Bad link" in r.text and "Broken" in r.text


# -- actions -----------------------------------------------------------------------------------


def test_approve_makes_claim_reviewed(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    before = section(text(admin_client.get(f"/p/{BREAD}")))
    assert UNREVIEWED in before and REVIEWED not in before and 'class="pt pt-most_likely"' in before
    r = post(admin_client, action="approve", claim_id=claim_id)
    assert r.status_code == 303 and r.headers["location"] == PAGE
    row = claims_of(session, check.id)[0]
    assert row.status == "reviewed" and row.reviewed_at is not None
    part = section(text(admin_client.get(f"/p/{BREAD}")))
    assert UNREVIEWED not in part and REVIEWED in part and QUOTE in part
    assert 'class="pt pt-confirmed"' in part  # the point itself is rated Confirmed source
    html = admin_client.get(PAGE).text
    assert f'name="claim_id" value="{claim_id}"' not in html and 'value="approve_all"' not in html


def test_reject_hides_claim_and_keeps_note(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    r = post(admin_client, action="reject", claim_id=claim_id, review_note="  not the maker's site ")
    assert r.status_code == 303
    row = claims_of(session, check.id)[0]
    assert row.status == "rejected" and row.review_note == "not the maker's site" and row.reviewed_at is not None
    assert "not the maker&#39;s site" in admin_client.get(PAGE).text
    assert QUOTE not in section(text(admin_client.get(f"/p/{BREAD}")))


def test_approve_all_only_touches_unreviewed(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    first = add_check(session, ["a1", "a2", "a3"])
    other = add_check(session, ["b1"])
    rejected = claims_of(session, first)[2].id
    assert post(admin_client, action="reject", claim_id=rejected, review_note="wrong").status_code == 303
    r = post(admin_client, action="approve_all", check_id=first)
    assert r.status_code == 303 and r.headers["location"] == PAGE
    rows = claims_of(session, first)
    assert [c.status for c in rows] == ["reviewed", "reviewed", "rejected"]
    assert rows[2].review_note == "wrong"
    assert [c.status for c in claims_of(session, other)] == ["unreviewed"]
    assert post(admin_client, action="approve_all", check_id=first).status_code == 409  # nothing left


def test_already_reviewed_is_409(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    assert post(admin_client, action="approve", claim_id=claim_id).status_code == 303
    for action in ("approve", "reject"):
        r = post(admin_client, action=action, claim_id=claim_id)
        assert r.status_code == 409 and "already reviewed" in r.text
    assert claims_of(session, check.id)[0].status == "reviewed"
    assert post(admin_client, action="approve", claim_id=999999).status_code == 409
    assert post(admin_client, action="approve_all", check_id=999999).status_code == 409


def test_unknown_action_is_400(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    r = post(admin_client, action="delete", claim_id=claim_id)
    assert r.status_code == 400 and "Unknown action." in r.text
    assert claims_of(session, check.id)[0].status == "unreviewed"


def test_review_never_changes_product_or_ingredient_data(admin_client, session):
    start(admin_client)
    check = only_check(session)
    session.expire_all()
    product = session.get(Product, BREAD)
    before = (product.result, product.allergens_tags, product.traces_tags, product.rules_version)
    ingredients_before = session.execute(select(Ingredient.id, Ingredient.status, Ingredient.allergens)).all()
    claim_id = claims_of(session, check.id)[0].id
    assert post(admin_client, action="approve", claim_id=claim_id).status_code == 303
    second = add_check(session, ["x1", "x2"])
    assert post(admin_client, action="reject", claim_id=claims_of(session, second)[0].id).status_code == 303
    assert post(admin_client, action="approve_all", check_id=second).status_code == 303
    session.expire_all()
    product = session.get(Product, BREAD)
    assert (product.result, product.allergens_tags, product.traces_tags, product.rules_version) == before
    assert session.execute(select(Ingredient.id, Ingredient.status, Ingredient.allergens)).all() == ingredients_before
