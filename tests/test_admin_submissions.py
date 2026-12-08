"""Admin review queue for shopper label submissions (Task 5 of the label-photo plan)."""

import re
from base64 import b64encode
from datetime import timedelta

import pytest
from sqlalchemy import func, select
from test_scan import NOW
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import (
    CategoryAverage,
    Ingredient,
    LabelSubmission,
    Product,
    WantedBarcode,
)
from ingredientsbuddy.off import normalize_barcode
from ingredientsbuddy.submissions import SavedFields, save_submission

NEW = "0099999999990"
EVIL = "<script>alert(1)</script>"


def basic():
    return {"Authorization": "Basic " + b64encode(b"admin:test-admin-password").decode()}


@pytest.fixture
def admin(make_client, session):  # noqa: F811
    session.add(
        CategoryAverage(category_tag="en:breads", label="Breads", product_count=900, stats={})
    )
    session.commit()
    c = make_client()
    c.headers.update(basic())
    return c


def submit(session, code=NEW, ingredients="yeast, water", name="Plain Bread", created=NOW, **kw):
    if session.get(WantedBarcode, code) is None:
        session.add(WantedBarcode(barcode=code, reason="not_found", first_seen=NOW, last_seen=NOW))
        session.commit()
    fields = SavedFields(
        name=name, brand="Acme", size_text="1 lb", ingredients_text=ingredients,
        serving_size_g=28.0, nutriments={"sodium_serving": 0.1}, category_tag="en:breads",
    )
    save_submission(
        session, normalize_barcode(code), fields, read_json=kw.get("read_json", {"ingredients_text": ingredients}),
        model="claude-haiku-5-5", cost_usd=0.0003, client_hash="h", now=created,
    )
    return session.scalars(select(LabelSubmission).where(LabelSubmission.barcode == code)).one()


def csrf_of(html):
    return re.search(r'name="csrf" value="([^"]+)"', html).group(1)


def form(csrf, action, **over):
    data = {
        "csrf": csrf, "action": action, "name": "Plain Bread", "brand": "Acme", "size_text": "1 lb",
        "ingredients_text": "yeast, water", "serving_size_g": "28", "category_tag": "en:breads",
        "sodium_mg": "100", "review_note": "",
    }
    data.update(over)
    return data


def test_admin_requires_password_for_submissions(make_client):  # noqa: F811
    c = make_client()
    assert c.get("/admin/submissions").status_code == 401


def test_nav_links_submissions(admin):
    for path in ("/admin", "/admin/ingredients", "/admin/wanted", "/admin/submissions"):
        assert 'href="/admin/submissions"' in admin.get(path).text, path


def test_queue_lists_pending_first(admin, session):
    old = submit(session, code="0099999999983", name="Older", created=NOW - timedelta(days=2))
    old.status = "approved"
    session.commit()
    submit(session, code=NEW, name="Newer pending")
    html = admin.get("/admin/submissions").text
    assert html.index("Newer pending") < html.index("Older")


def test_edit_page_shows_read_and_saved(admin, session):
    sub = submit(session, read_json={"ingredients_text": "YEAST, WATER (as read)"})
    html = admin.get(f"/admin/submissions/{sub.id}").text
    assert "YEAST, WATER (as read)" in html and "yeast, water" in html
    assert 'value="Breads"' not in html and 'value="en:breads"' in html


def test_admin_escapes_submission_text(admin, session):
    sub = submit(session, ingredients="salt, " + EVIL, name=EVIL, read_json={"ingredients_text": EVIL})
    for path in ("/admin/submissions", f"/admin/submissions/{sub.id}"):
        html = admin.get(path).text
        assert "<script>alert" not in html, path
        assert "&lt;script&gt;" in html, path


def test_post_requires_csrf(admin, session):
    sub = submit(session)
    r = admin.post(f"/admin/submissions/{sub.id}", data=form("wrong", "approve"))
    assert r.status_code == 403
    session.expire_all()
    assert session.get(LabelSubmission, sub.id).status == "pending"


def test_save_edits_keeps_pending(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    r = admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "save", name="Better Name"),
                   follow_redirects=False)
    assert r.status_code == 303
    session.expire_all()
    assert session.get(LabelSubmission, sub.id).status == "pending"
    assert session.get(Product, NEW).name == "Better Name"
    assert session.scalar(select(func.count()).select_from(Ingredient)) == 0  # still match-only


def test_save_refuses_unread_words(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    r = admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve", ingredients_text="yeast, [?]"))
    assert r.status_code == 400
    session.expire_all()
    assert session.get(LabelSubmission, sub.id).status == "pending"


def test_approve_researches_and_shows_in_recent(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    r = admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve"), follow_redirects=False)
    assert r.status_code == 303
    session.expire_all()
    s = session.get(LabelSubmission, sub.id)
    assert s.status == "approved" and s.reviewed_at is not None
    names = set(session.scalars(select(Ingredient.canonical_name)))
    assert "yeast" in names  # researched after approval
    html = admin.get(f"/p/{NEW}").text
    assert "Not yet reviewed" not in html


def test_reject_user_product_deletes_it(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "reject", review_note="blurry"))
    session.expire_all()
    s = session.get(LabelSubmission, sub.id)
    assert s.status == "rejected" and s.review_note == "blurry"
    assert session.get(Product, NEW) is None
    assert session.scalar(select(func.count()).select_from(WantedBarcode)) == 1  # still wanted


def test_reject_off_user_restores_off(admin, session, off):  # noqa: F811
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.off import OffClient
    from ingredientsbuddy.products import get_product

    code = "0088888888884"
    off.patches[code] = dict(ingredients_text_en="", ingredients_text="")
    get_product(session, OffClient(get_settings()), code, NOW)
    sub = submit(session, code=code)
    assert session.get(Product, code).source == "off+user"
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "reject"))
    session.expire_all()
    p = session.get(Product, code)
    assert p.source == "off" and p.ingredients_text is None
    assert p.name  # OFF's name kept
    assert session.get(LabelSubmission, sub.id).status == "rejected"


def test_reject_off_user_removes_label_source_claims(session, off):  # noqa: F811
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.models import ProductIngredientSource, SourceCheck
    from ingredientsbuddy.off import OffClient
    from ingredientsbuddy.products import get_product
    from ingredientsbuddy.submissions import reject

    code = "0088888888884"
    off.patches[code] = dict(ingredients_text_en="", ingredients_text="")
    get_product(session, OffClient(get_settings()), code, NOW)
    sub = submit(session, code=code, ingredients="maltodextrin (corn), salt")
    malto = Ingredient(canonical_name="maltodextrin", status="ai")
    check = SourceCheck(barcode=code, status="done", client_hash="h")
    session.add_all([malto, check])
    session.flush()
    claim = dict(barcode=code, ingredient_id=malto.id, label_name="maltodextrin", source_material="corn")
    session.add_all([
        ProductIngredientSource(**claim, evidence="label", quote="corn"),
        ProductIngredientSource(**claim, evidence="web", quote="made from corn", status="unreviewed",
                                check_id=check.id),
    ])
    session.commit()
    reject(session, sub.id, None, NOW)
    session.expire_all()
    rows = session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.barcode == code))
    assert [(r.evidence, r.quote) for r in rows] == [("web", "made from corn")]


# --- visibility (Task 6) ---


def test_recent_hides_unreviewed_user_products(admin, session):
    submit(session)
    admin.get(f"/p/{NEW}")  # builds the (match-only) result
    assert session.get(Product, NEW).result is not None
    assert "Plain Bread" not in admin.get("/recent").text


def test_recent_shows_approved_user_products(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve"))
    assert "Plain Bread" in admin.get("/recent").text


def test_export_excludes_unreviewed_and_includes_approved(admin, session):
    from ingredientsbuddy.opendata import serialize_products

    submit(session)
    admin.get(f"/p/{NEW}")
    session.expire_all()
    assert [p["barcode"] for p in serialize_products(session)] == []
    sub = session.scalars(select(LabelSubmission)).one()
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve"))
    session.expire_all()
    rows = serialize_products(session)
    assert [(p["barcode"], p["source"]) for p in rows] == [(NEW, "user")]


def test_definitions_explains_photo_adding(admin):
    html = admin.get("/definitions").text.replace("&#39;", "'")
    assert "Adding a product with photos" in html
    assert "Anthropic" in html and "never store the photos" in html
    assert "open data" in html


# --- final-review fixes ---


def test_action_on_vanished_product_is_not_a_500(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    session.delete(session.get(Product, NEW))
    session.commit()
    r = admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve"))
    assert r.status_code == 409


def test_admin_form_body_capped(admin, session):
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    from urllib.parse import urlencode

    data = urlencode(form(csrf, "save", review_note="n" * 200_000)).encode()
    r = admin.post(f"/admin/submissions/{sub.id}", content=iter([data]),
                   headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 413


def test_approve_and_reject_are_traced_in_the_barcode_thread(admin, session, monkeypatch):
    from test_tracing import FakeLangSmith, metadata, turn_on

    from ingredientsbuddy import tracing

    monkeypatch.setattr(tracing, "_client", None)
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    sub = submit(session)
    csrf = csrf_of(admin.get(f"/admin/submissions/{sub.id}").text)
    admin.post(f"/admin/submissions/{sub.id}", data=form(csrf, "approve"), follow_redirects=False)
    other = submit(session, code="0012345678912")
    admin.post(f"/admin/submissions/{other.id}", data=form(csrf, "reject"), follow_redirects=False)
    tracing.client().flush()
    roots = {r["name"]: r for r in fake.created if r.get("parent_run_id") is None}
    assert metadata(roots["submission approved"])["thread_id"] == NEW.lstrip("0").zfill(13)
    assert metadata(roots["submission rejected"])["thread_id"] == "0012345678912"
    research = [r for r in fake.created if r["name"] == "research ingredient"]
    assert all(r.get("parent_run_id") for r in research)  # research nests under the approval
