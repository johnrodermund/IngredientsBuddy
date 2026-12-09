"""Admin review of ingredient source web checks, and the knowledge-base gaps list (label sources we
don't list)."""

import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from test_admin import basic, token_of
from test_scan import BREAD
from test_source_check_web import EVIL, FAQ, claim, iid, source_client, squash, start, text  # noqa: F401
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import Ingredient, LabelSubmission, Product, ProductIngredientSource, SourceCheck
from ingredientsbuddy.source_checks import unlisted_sources

PAGE = "/admin/source-checks"
NOW = datetime.now(UTC)


@pytest.fixture
def admin_client(source_client):  # noqa: F811
    c = source_client()
    c.headers.update(basic())
    return c


def only_check(session):
    session.expire_all()
    return session.scalars(select(SourceCheck)).one()


def claims_of(session, check_id):
    session.expire_all()
    return session.scalars(
        select(ProductIngredientSource)
        .where(ProductIngredientSource.check_id == check_id)
        .order_by(ProductIngredientSource.id)
    ).all()


def post(client, **data):
    """POST an action; the form token is read once (reviewed claims have no forms to read it from)."""
    if not hasattr(client, "csrf"):
        client.csrf = token_of(client.get(PAGE).text)
    data.setdefault("csrf", client.csrf)
    return client.post(PAGE, data=data, follow_redirects=False)


def add_check(session, quotes=(), **kw):
    """A stored check of BREAD (scanned already) with one web claim per quote."""
    fields = {"barcode": BREAD, "status": "done", "client_hash": "x", "created_at": NOW, "cost_usd": Decimal("0.01")}
    check = SourceCheck(**{**fields, **kw})
    session.add(check)
    session.flush()
    for q in quotes:
        session.add(ProductIngredientSource(
            barcode=BREAD, ingredient_id=iid(session, "maltodextrin"), label_name="maltodextrin",
            source_material="corn", matched=True, evidence="web", quote=q, url=FAQ, title="Brandx FAQ",
            status="unreviewed", check_id=check.id,
        ))
    session.commit()
    return check.id


# -- auth, nav, CSRF ---------------------------------------------------------------------------


def test_requires_password(source_client):  # noqa: F811
    c = source_client()
    assert c.get(PAGE).status_code == 401
    assert c.post(PAGE, data={"action": "approve", "claim_id": 1}).status_code == 401
    assert c.get(PAGE, headers=basic(password="nope")).status_code == 401


def test_nav_links_the_page(admin_client):
    for path in ("/admin", "/admin/allergen-checks", PAGE):
        assert f'href="{PAGE}"' in admin_client.get(path).text


def test_action_needs_csrf(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    for action, extra in (("approve", {"claim_id": claim_id}), ("reject", {"claim_id": claim_id}),
                          ("approve_all", {"check_id": check.id})):
        r = admin_client.post(PAGE, data={"csrf": "x", "action": action, **extra})
        assert r.status_code == 403
    assert claims_of(session, check.id)[0].status == "unreviewed"


# -- the list ----------------------------------------------------------------------------------


def test_lists_claims_of_a_check(admin_client, session):
    start(admin_client)
    check = only_check(session)
    r = admin_client.get(PAGE)
    assert r.status_code == 200 and 'name="robots" content="noindex' in r.text
    html = squash(text(r))
    assert f'href="/p/{BREAD}/source-check/{check.id}"' in html
    assert "maltodextrin" in html and "<td>corn</td>" in html
    assert "Our maltodextrin is made from corn." in html
    assert f'<a href="{FAQ}" rel="noopener nofollow">Brandx FAQ</a>' in html
    assert "unreviewed" in html and "$0.020" in html
    claim_id = claims_of(session, check.id)[0].id
    assert f'name="claim_id" value="{claim_id}"' in html
    assert f'name="check_id" value="{check.id}"' in html
    for action in ("approve", "reject", "approve_all"):
        assert f'name="action" value="{action}"' in html


def test_flagged_first_then_newest_failed_shown_running_not(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    day = timedelta(days=1)
    add_check(session, ["quote-old-flagged"], created_at=NOW - 3 * day, flagged=True)
    add_check(session, ["quote-older"], created_at=NOW - 2 * day)
    add_check(session, ["quote-newest"], created_at=NOW - day)
    add_check(session, status="failed", error="TimeoutError", created_at=NOW - 4 * day)
    running = add_check(session, status="running", created_at=NOW)
    html = squash(text(admin_client.get(PAGE)))
    order = [html.index(q) for q in ("quote-old-flagged", "quote-newest", "quote-older", "TimeoutError")]
    assert order == sorted(order)
    assert "flagged" in html
    assert f"/source-check/{running}\"" not in html


def test_reviewed_claims_have_no_buttons(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    assert post(admin_client, action="approve", claim_id=claim_id).status_code == 303
    html = admin_client.get(PAGE).text
    assert f'value="{claim_id}"' not in html and 'value="approve_all"' not in html
    assert "reviewed" in html


def test_escapes_web_text_and_links_only_web_urls(admin_client, session):
    admin_client.state["claims"] = lambda s: [
        claim(s, quote=EVIL, title=EVIL),
        claim(s, name="sugar", source="cane", quote="q2", url="javascript:alert(1)", title="Bad link"),
        claim(s, source="wheat", quote="q3", url="http://[bad", title="Broken"),
    ]
    start(admin_client)
    r = admin_client.get(PAGE)
    assert r.status_code == 200
    assert EVIL not in r.text and "&lt;script&gt;" in r.text
    assert 'href="javascript:' not in r.text and 'href="http://[bad' not in r.text
    assert "Bad link" in r.text and "Broken" in r.text


# -- actions -----------------------------------------------------------------------------------


def test_approve_claim_then_409(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    r = post(admin_client, action="approve", claim_id=claim_id)
    assert r.status_code == 303 and r.headers["location"] == PAGE
    row = claims_of(session, check.id)[0]
    assert row.status == "reviewed" and row.reviewed_at is not None
    assert post(admin_client, action="approve", claim_id=claim_id).status_code == 409
    assert post(admin_client, action="reject", claim_id=claim_id).status_code == 409
    assert claims_of(session, check.id)[0].status == "reviewed"


def test_reject_claim_with_note(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    r = post(admin_client, action="reject", claim_id=claim_id, review_note="  not the maker's site ")
    assert r.status_code == 303
    row = claims_of(session, check.id)[0]
    assert row.status == "rejected" and row.review_note == "not the maker's site"
    assert "not the maker&#39;s site" in admin_client.get(PAGE).text
    assert post(admin_client, action="approve", claim_id=claim_id).status_code == 409


def test_approve_all_in_one_check_only(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    first = add_check(session, ["a1", "a2", "a3"])
    other = add_check(session, ["b1"])
    rejected = claims_of(session, first)[2].id
    assert post(admin_client, action="reject", claim_id=rejected).status_code == 303
    r = post(admin_client, action="approve_all", check_id=first)
    assert r.status_code == 303 and r.headers["location"] == PAGE
    assert [c.status for c in claims_of(session, first)] == ["reviewed", "reviewed", "rejected"]
    assert [c.status for c in claims_of(session, other)] == ["unreviewed"]
    assert post(admin_client, action="approve_all", check_id=first).status_code == 409  # nothing left


def test_unknown_action_400_unknown_claim_409(admin_client, session):
    start(admin_client)
    check = only_check(session)
    claim_id = claims_of(session, check.id)[0].id
    r = post(admin_client, action="delete", claim_id=claim_id)
    assert r.status_code == 400 and "Unknown action." in r.text
    assert post(admin_client, action="approve", claim_id=999999).status_code == 409
    assert post(admin_client, action="approve_all", check_id=999999).status_code == 409
    assert claims_of(session, check.id)[0].status == "unreviewed"


def test_label_rows_cannot_be_reviewed(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    add_check(session, ["x"])  # so the page has a form to read the token from
    session.expire_all()
    label = session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "label")).first()
    assert label is not None  # "modified starch (corn)" on the label
    assert post(admin_client, action="approve", claim_id=label.id).status_code == 409


def test_review_never_changes_product_or_ingredient_data(admin_client, session):
    start(admin_client)
    check = only_check(session)
    session.expire_all()
    product = session.get(Product, BREAD)
    before = (product.result, product.allergens_tags, product.traces_tags, product.rules_version)
    ing = session.get(Ingredient, iid(session, "maltodextrin"))
    ing_before = (ing.allergens, ing.allergens_possible, ing.source_materials, ing.status, ing.needs_review)
    claim_id = claims_of(session, check.id)[0].id
    assert post(admin_client, action="reject", claim_id=claim_id).status_code == 303
    second = add_check(session, ["x1", "x2"])
    assert post(admin_client, action="approve", claim_id=claims_of(session, second)[0].id).status_code == 303
    assert post(admin_client, action="approve_all", check_id=second).status_code == 303
    session.expire_all()
    product = session.get(Product, BREAD)
    assert (product.result, product.allergens_tags, product.traces_tags, product.rules_version) == before
    ing = session.get(Ingredient, iid(session, "maltodextrin"))
    assert (ing.allergens, ing.allergens_possible, ing.source_materials, ing.status, ing.needs_review) == ing_before


# -- sources the label names that we don't list ------------------------------------------------


def _gap_fixture(session):
    """Label rows on several products; returns (maltodextrin id, sugar id)."""
    malto, sugar = iid(session, "maltodextrin"), iid(session, "sugar")

    def product(code, source="off", submission=None):
        session.add(Product(barcode=code, name=f"P{code}", ingredients_text="maltodextrin", source=source))
        if submission:
            session.add(LabelSubmission(barcode=code, status=submission, client_hash="x", model="m"))

    def row(code, ingredient_id, source, matched=False, evidence="label"):
        session.add(ProductIngredientSource(
            barcode=code, ingredient_id=ingredient_id, label_name="maltodextrin", source_material=source,
            matched=matched, evidence=evidence, quote=source,
            status="unreviewed" if evidence == "web" else None,
        ))

    product("0000000000011")
    row("0000000000011", malto, "rice")
    row("0000000000011", malto, "rice")  # listed twice on one label: still one product
    row("0000000000011", sugar, "coconut")
    row("0000000000011", malto, "corn", matched=True)  # one we list
    product("0000000000022")
    row("0000000000022", malto, "rice")
    product("0000000000033", source="user", submission="pending")  # unreviewed shopper submission
    row("0000000000033", malto, "rice")
    row("0000000000033", malto, "pea")
    product("0000000000044", source="user")  # shopper-filled, no submission row: unreviewed too
    row("0000000000044", malto, "rice")
    product("0000000000055", source="off+user", submission="approved")  # reviewed by the owner
    row("0000000000055", malto, "rice")
    product("0000000000066", source="off+user", submission="rejected")  # latest not approved
    row("0000000000066", malto, "rice")
    session.commit()
    return malto, sugar


def test_unlisted_sources_counts_distinct_visible_products(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    malto, sugar = _gap_fixture(session)
    got = [(u.ingredient_id, u.source_material, u.products) for u in unlisted_sources(session)]
    assert got == [(malto, "rice", 3), (sugar, "coconut", 1)]


def test_page_lists_unlisted_sources_with_editor_links(admin_client, session):
    admin_client.get(f"/p/{BREAD}")
    malto, sugar = _gap_fixture(session)
    html = squash(text(admin_client.get(PAGE)))
    assert "Sources the label names that we don't list" in html
    assert f'<tr><td><a href="/admin/ingredients/{malto}">maltodextrin</a></td><td>rice</td><td>3</td></tr>' in html
    assert f'<tr><td><a href="/admin/ingredients/{sugar}">sugar</a></td><td>coconut</td><td>1</td></tr>' in html
    assert "<td>pea</td>" not in html
