"""Allergen web check pages: the product-page button, the progress/result page, and admin review."""

import re

import pytest
from fakes import FakeBudget, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_admin_submissions import basic, csrf_of
from test_scan import BREAD, DRAFTS, make_deps
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.allergen_check import CheckOutcome, Evidence, Verdict
from ingredientsbuddy.allergen_checks import run_check
from ingredientsbuddy.models import AllergenCheck
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

UNREVIEWED = "Unreviewed web check, not verified by us"
REVIEWED = "Reviewed by us"
EVIL = "<script>alert(1)</script>"


def outcome(quote="Contains: wheat, milk", verdict="confirmed", allergen="wheat"):
    return CheckOutcome(
        [Verdict(allergen, verdict, [Evidence("https://maker.example/bread", "Maker", quote)] if verdict != "not_found" else [], "")],
        "Summary from the web.", 2, [], 0.03,
    )


@pytest.fixture
def check_client(make_client):  # noqa: F811
    """A client whose checks run synchronously with a fake agent; .agent_result sets the outcome."""
    state = {"result": outcome(), "launched": []}

    def agent(facts, scope):
        return state["result"]

    def launcher(check_id, agent_fn):
        state["launched"].append(check_id)
        if state.get("run", True):
            run_check(check_id, agent_fn)

    def build(**kw):
        make_client()  # adds the category average the scan needs
        deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
        app = create_app(deps_override=deps, limiter=RateLimiter(100), check_agent=agent, check_launcher=launcher)
        c = TestClient(app, **kw)
        c.state = state
        return c

    return build


def start(client, allergen=""):
    client.get(f"/p/{BREAD}")
    return client.post(f"/p/{BREAD}/allergen-check", data={"allergen": allergen}, follow_redirects=False)


def text(r):
    return r.text.replace("&#39;", "'")


def test_button_on_scored_page(check_client):
    html = check_client().get(f"/p/{BREAD}").text
    assert f'action="/p/{BREAD}/allergen-check"' in html and "Double-check allergens on the web" in html
    assert '<option value="corn">' in html


def test_no_button_on_not_scored_page(check_client, off):  # noqa: F811
    off.patches[BREAD] = {"product_type": "petfood"}
    assert "allergen-check" not in check_client().get(f"/p/{BREAD}").text


def test_start_redirects_and_shows_result(check_client, session):
    c = check_client()
    r = start(c)
    check = session.scalars(select(AllergenCheck)).one()
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}/allergen-check/{check.id}"
    html = text(c.get(r.headers["location"]))
    assert "Contains: wheat, milk" in html and "https://maker.example/bread" in html
    assert UNREVIEWED in html
    assert "Summary from the web." not in html  # model-written text with no source: admin only


def test_single_allergen_scope_is_stored(check_client, session):
    start(check_client(), allergen="corn")
    assert session.scalars(select(AllergenCheck)).one().scope == "corn"


def test_running_page_refreshes(check_client, session):
    c = check_client()
    c.state["run"] = False
    r = start(c)
    html = c.get(r.headers["location"]).text
    assert '<meta http-equiv="refresh" content="4">' in html and 'data-usual="60"' in html


def test_result_labelled_unreviewed_then_reviewed(check_client, session):
    c = check_client()
    loc = start(c).headers["location"]
    check = session.scalars(select(AllergenCheck)).one()
    session.expire_all()
    check = session.get(AllergenCheck, check.id)
    check.status = "reviewed"
    session.commit()
    html = text(c.get(loc))
    assert REVIEWED in html and UNREVIEWED not in html


def test_not_found_copy_says_not_free(check_client):
    c = check_client()
    c.state["result"] = outcome(verdict="not_found", allergen="sesame")
    html = text(c.get(start(c).headers["location"]))
    assert "no mention found (this does not mean it's free of sesame)" in html


def test_product_page_shows_latest_check(check_client):
    c = check_client()
    loc = start(c).headers["location"]
    html = text(c.get(f"/p/{BREAD}"))
    assert UNREVIEWED in html and f'href="{loc}"' in html


def test_rejected_check_is_404(check_client, session):
    c = check_client()
    loc = start(c).headers["location"]
    session.expire_all()
    check = session.scalars(select(AllergenCheck)).one()
    check.status = "rejected"
    session.commit()
    assert c.get(loc).status_code == 404


def test_wrong_barcode_is_404(check_client, session):
    c = check_client()
    start(c)
    check = session.scalars(select(AllergenCheck)).one()
    assert c.get(f"/p/0099999999990/allergen-check/{check.id}").status_code == 404


def test_reuse_does_not_launch_again(check_client):
    c = check_client()
    start(c)
    start(c)
    assert len(c.state["launched"]) == 1


def test_limit_page(check_client, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_ALLERGEN_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    c = check_client()
    start(c, allergen="corn")
    r = start(c, allergen="sesame")
    assert r.status_code == 429 and "allergen checks" in r.text.lower()


def test_bad_scope_goes_back(check_client):
    r = start(check_client(), allergen="banana")
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}"


def test_failed_check_offers_retry(check_client):
    from ingredientsbuddy.db import session_scope

    c = check_client()
    loc = start(c).headers["location"]

    with session_scope() as s:
        s.scalars(select(AllergenCheck)).one().status = "failed"
    html = text(c.get(loc))
    assert "couldn't finish the check" in html and f'action="/p/{BREAD}/allergen-check"' in html


def test_cited_text_is_escaped(check_client):
    c = check_client()
    c.state["result"] = outcome(quote=EVIL)
    loc = start(c).headers["location"]
    for page in (c.get(loc).text, c.get(f"/p/{BREAD}").text):
        assert EVIL not in page


# -- admin ------------------------------------------------------------------------------------


@pytest.fixture
def admin_client(check_client):
    c = check_client()
    c.headers.update(basic())
    return c


def test_admin_requires_password_checks(check_client):
    assert check_client().get("/admin/allergen-checks").status_code == 401


def test_admin_lists_disagreeing_first(admin_client, session):
    start(admin_client, allergen="corn")  # wheat confirmed, but scope corn -> fake returns wheat; fine
    session.expire_all()
    first = session.scalars(select(AllergenCheck)).one()
    first.disagrees = False
    session.add(AllergenCheck(barcode=BREAD, scope="milk", status="done", client_hash="x", disagrees=True,
                              result_json=outcome().to_json()))
    session.commit()
    html = text(admin_client.get("/admin/allergen-checks")).lower()
    assert html.index("<td>milk</td>") < html.index("<td>corn</td>")
    assert 'href="/admin/allergen-checks"' in admin_client.get("/admin").text


def test_admin_approve_and_reject_check(admin_client, session):
    start(admin_client)
    check = session.scalars(select(AllergenCheck)).one()
    csrf = csrf_of(admin_client.get("/admin/allergen-checks").text)
    r = admin_client.post("/admin/allergen-checks", data={"csrf": csrf, "check_id": check.id, "action": "approve"},
                          follow_redirects=False)
    assert r.status_code == 303
    session.expire_all()
    assert session.get(AllergenCheck, check.id).status == "reviewed"
    r = admin_client.post("/admin/allergen-checks", data={"csrf": csrf, "check_id": check.id, "action": "reject"})
    assert r.status_code == 409  # already reviewed


def test_admin_check_action_needs_csrf(admin_client, session):
    start(admin_client)
    check = session.scalars(select(AllergenCheck)).one()
    r = admin_client.post("/admin/allergen-checks", data={"csrf": "x", "check_id": check.id, "action": "approve"})
    assert r.status_code == 403


def test_admin_sees_model_summary(admin_client):
    start(admin_client)
    assert "Summary from the web." in admin_client.get("/admin/allergen-checks").text


def test_admin_escapes_cited_text(admin_client, session):
    admin_client.state["result"] = outcome(quote=EVIL)
    start(admin_client)
    assert EVIL not in admin_client.get("/admin/allergen-checks").text
    assert re.search("&lt;script&gt;", admin_client.get("/admin/allergen-checks").text)


# -- wait panels ------------------------------------------------------------------------------


def test_wait_panels_on_slow_steps(check_client, off):  # noqa: F811
    c = check_client()
    home = c.get("/").text
    assert 'id="looking-up"' in home and 'data-usual="20"' in home and "data-wait-seconds" in home
    product = c.get(f"/p/{BREAD}").text
    assert 'data-wait="allergen-check-wait"' in product and 'id="allergen-check-wait"' in product
    off.patches["0099999999990"] = {"product_type": "petfood"}
    not_food = c.get("/p/0099999999990").text
    assert 'data-wait="anyway-wait"' in not_food and 'id="anyway-wait"' in not_food and 'data-usual="20"' in not_food
