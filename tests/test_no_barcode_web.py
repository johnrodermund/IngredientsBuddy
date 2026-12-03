"""The no-barcode add flow, and no-barcode products on the other pages."""

from sqlalchemy import select
from test_add_web import env, read, save_form  # noqa: F401  (fixtures)
from test_web import off  # noqa: F401  (fixture)

from ingredientsbuddy.models import Product
from ingredientsbuddy.nobarcode import base_id, ingredient_names

NB = "no-barcode"
SAVE = f"/add/{NB}/save"
ID = base_id(ingredient_names("wheat flour, water, salt"))


def text(r):
    return r.text.replace("&#39;", "'")


def token(env):
    r = read(env.client, code=NB)
    assert r.status_code == 200, r.text
    return r.json()["token"]


def save(env, **kw):
    return env.client.post(SAVE, data=save_form(token(env), **kw), follow_redirects=False)


def test_home_links_to_no_barcode(env):
    assert 'href="/add/no-barcode"' in env.client.get("/").text


def test_page_has_required_name_and_no_barcode_copy(env):
    html = env.client.get(f"/add/{NB}").text
    assert f'action="{SAVE}"' in html and 'data-code="no-barcode"' in html
    assert '<input name="name" maxlength="200" required>' in html
    assert "Barcode no-barcode" not in html and "type=add" not in html


def test_read_works_without_lookup(env):
    token(env)
    assert not env.off.calls  # no Open Food Facts lookup for a product with no barcode


def test_save_without_name_refused(env, session):
    r = save(env, name="  ")
    assert r.status_code == 400 and "give the product a name" in r.text
    assert session.scalars(select(Product)).first() is None


def test_save_new_product_redirects_to_nb_page(env, session):
    r = save(env)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{ID}"
    assert session.get(Product, ID).name == "Plain Crackers"
    page = env.client.get(f"/p/{ID}")
    assert page.status_code == 200 and "Plain Crackers" in page.text


def test_same_label_again_shows_match_page(env, session):
    save(env)
    r = save(env, name="Crackers")
    html = text(r)
    assert r.status_code == 200 and "Is it one of these?" in html
    assert "Plain Crackers" in html and f'href="/p/{ID}"' in html
    assert 'name="different" value="1"' in html and 'name="token"' in html
    assert 'value="Crackers"' in html and 'value="wheat flour, water, salt"' in html
    assert len(session.scalars(select(Product)).all()) == 1  # nothing saved yet


def test_different_product_saves_with_suffix(env, session):
    save(env)
    r = env.client.post(SAVE, data=save_form(token(env), name="Other Crackers", different="1"),
                        follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{ID}-2"


def test_expired_token_on_resubmit(env):
    r = env.client.post(SAVE, data=save_form("bogus", different="1"), follow_redirects=False)
    assert r.status_code == 400 and "expired" in r.text


def test_match_page_escapes_name(env, session):
    save(env, name="<script>x</script>")
    html = save(env, name="Crackers").text
    assert "<script>x</script>" not in html and "&lt;script&gt;" in html


def test_save_rate_limit_applies(env, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_LABEL_SAVES_PER_DAY", "1")
    get_settings.cache_clear()
    client = env.build()
    t = read(client, code=NB).json()["token"]
    assert client.post(SAVE, data=save_form(t), follow_redirects=False).status_code == 303
    t = read(client, code=NB).json()["token"]
    r = client.post(SAVE, data=save_form(t, different="1"), follow_redirects=False)
    assert r.status_code == 429


def test_match_page_does_not_use_a_save_slot(env, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_LABEL_SAVES_PER_DAY", "2")
    get_settings.cache_clear()
    client = env.build()
    for different in ("", "", "1"):  # save, match page, save
        t = read(client, code=NB).json()["token"]
        r = client.post(SAVE, data=save_form(t, different=different), follow_redirects=False)
    assert r.status_code == 303


# -- Task 4: no-barcode products on the other pages -------------------------------------------


def test_unknown_nb_id_is_404(env):
    r = env.client.get("/p/nb-000000000000")
    assert r.status_code == 404 and not env.off.calls


def test_product_page_says_no_barcode(env, session):
    save(env)
    html = text(env.client.get(f"/p/{ID}"))
    assert "No barcode" in html and f"barcode {ID}" not in html
    assert f'action="/p/{ID}/allergen-check"' in html


def test_admin_submissions_tag_no_barcode(env, session):
    from test_admin_submissions import basic

    save(env)
    html = env.client.get("/admin/submissions", headers=basic()).text
    assert "No barcode" in html and "Plain Crackers" in html


def test_nb_product_kept_out_of_recent_until_approved(env, session):
    save(env)
    assert "Plain Crackers" not in env.client.get("/recent").text


# -- final review fixes -----------------------------------------------------------------------


def test_rejected_id_is_never_handed_out_again(env, session):
    from ingredientsbuddy.models import LabelSubmission
    from ingredientsbuddy.submissions import reject
    from datetime import UTC, datetime

    save(env)
    sub = session.scalars(select(LabelSubmission)).one()
    reject(session, sub.id, "not a real product", datetime.now(UTC))
    r = env.client.post(SAVE, data=save_form(token(env), name="Other Crackers"), follow_redirects=False)
    assert r.headers["location"] == f"/p/{ID}-2"  # old links, checks and traces of {ID} stay with it


def test_match_pages_are_rate_limited(env, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_NO_BARCODE_MATCHES_PER_HOUR", "2")
    get_settings.cache_clear()
    client = env.build()
    t = read(client, code=NB).json()["token"]
    client.post(SAVE, data=save_form(t), follow_redirects=False)  # saves (no match yet)
    statuses = [client.post(SAVE, data=save_form(t, name="Crackers"), follow_redirects=False).status_code
                for _ in range(3)]
    assert statuses == [200, 200, 429]


def test_save_trace_joins_the_new_products_thread(env, monkeypatch):
    from test_tracing import FakeLangSmith, metadata, turn_on

    from ingredientsbuddy import tracing

    monkeypatch.setattr(tracing, "_client", None)
    fake = FakeLangSmith()
    turn_on(monkeypatch, fake)
    save(env)
    tracing.client().flush()
    runs = {r["name"]: r for r in fake.created if r.get("parent_run_id") is None}
    updates = [u for u in getattr(fake, "updated", []) if u.get("id") == runs["label saved"]["id"]]
    threads = {metadata(runs["label saved"]).get("thread_id")} | {metadata(u).get("thread_id") for u in updates}
    assert ID in threads
    assert metadata(runs["label read"]).get("thread_id") != "no-barcode"  # no shared catch-all thread
