"""The origin web check on the product page: its button, its progress page and its web points."""

import re
from datetime import UTC, datetime, timedelta

import pytest
from fakes import FakeBudget, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_scan import BREAD, DRAFTS, make_deps
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Ingredient, OriginCheck, ProductOriginClaim
from ingredientsbuddy.origin_check import OriginClaim, OriginOutcome
from ingredientsbuddy.origin_checks import run_check
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

BUTTON = "Check where the ingredients come from"
UNREVIEWED = "unreviewed web check, not verified by us"
REVIEWED = "reviewed by us"
OFF_NOTE = "from Open Food Facts, entered by volunteers; not verified by us"
FAQ = "https://brandx.example/faq"
QUOTE = "Our flour is milled from wheat grown in Canada."


def made(place_text="Italy", place_key="it", quote="Baked in Italy.", url=FAQ):
    return OriginClaim(None, "made", place_text, place_key, quote, url, "Brandx FAQ")


@pytest.fixture
def origin_client(make_client, off, session, monkeypatch):  # noqa: F811
    """A client whose origin checks run synchronously with a fake agent; .state["claims"] sets what it
    finds (a callable taking the session). `on=True` allows 30 checks a day."""
    state = {"claims": lambda s: [grown_flour(s)], "launched": []}

    def agent(facts, scope):
        state["scope"] = scope
        return OriginOutcome(state["claims"](session), "Brandx says Canada.", "fake", 1, 0.02)

    def launcher(check_id, agent_fn):
        state["launched"].append(check_id)
        run_check(check_id, agent_fn)

    def build(on=True):
        if on:
            monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_DAY", "30")
            get_settings.cache_clear()
        make_client()  # adds the category average the scan needs
        app = create_app(
            deps_override=make_deps(FakeLLM(DRAFTS), FakeBudget()), limiter=RateLimiter(100),
            origin_agent=agent, origin_launcher=launcher,
        )
        c = TestClient(app)
        c.state = state
        return c

    return build


def iid(session, name) -> int:
    return session.scalars(select(Ingredient.id).where(Ingredient.canonical_name == name)).one()


def grown_flour(session, quote=QUOTE):
    return OriginClaim(iid(session, "whole wheat flour"), "grown", "Canada", "ca", quote, FAQ, "Brandx FAQ")


def text(r):
    return r.text.replace("&#39;", "'")


def squash(s):
    return re.sub(r"\s+", " ", s)


def section(html):
    found = re.search(r'<section id="origins">(.*?)</section>', html, re.S)
    assert found, "no #origins section"
    return squash(found.group(1))


def start(client):
    client.get(f"/p/{BREAD}")
    return client.post(f"/p/{BREAD}/origin-check", follow_redirects=False)


def today():
    d = datetime.now(UTC)
    return f"{d:%b} {d.day}, {d.year}"


def set_status(session, status):
    session.expire_all()
    for row in session.scalars(select(ProductOriginClaim)):
        row.status = status
    session.commit()


def test_off_by_default(origin_client):
    c = origin_client(on=False)
    page = text(c.get(f"/p/{BREAD}"))
    assert BUTTON not in page and "origin-check" not in page
    assert c.post(f"/p/{BREAD}/origin-check", follow_redirects=False).status_code == 404
    assert c.get(f"/p/{BREAD}/origin-check/1").status_code == 404
    assert c.state["launched"] == []


def test_button_and_flow_when_on(origin_client, session):
    c = origin_client()
    part = section(text(c.get(f"/p/{BREAD}")))
    assert BUTTON in part and f'action="/p/{BREAD}/origin-check"' in part
    assert 'data-wait="origin-check-wait"' in part and 'id="origin-check-wait"' in part
    r = start(c)
    assert r.status_code == 303
    check_id = session.scalars(select(OriginCheck.id)).one()
    assert r.headers["location"] == f"/p/{BREAD}/origin-check/{check_id}"
    assert c.state["launched"] == [check_id]
    assert c.state["scope"][0].ingredient_id == 0  # the product itself, then the ingredients
    progress = c.get(r.headers["location"])
    assert progress.status_code == 200 and "Canada" in text(progress)
    part = section(text(c.get(f"/p/{BREAD}")))
    assert "whole wheat flour:</strong> Canada" in part
    assert QUOTE in part and f'<a href="{FAQ}" rel="noopener nofollow">Brandx FAQ</a>' in part
    assert "Most likely" in part and UNREVIEWED in part and today() in part
    assert 'class="pt pt-most_likely"' in part  # on the map


def test_running_check_page_waits(origin_client, session):
    c = origin_client()
    c.get(f"/p/{BREAD}")
    session.add(OriginCheck(barcode=BREAD, status="running", client_hash="h", created_at=datetime.now(UTC)))
    session.commit()
    check_id = session.scalars(select(OriginCheck.id)).one()
    page = text(c.get(f"/p/{BREAD}/origin-check/{check_id}"))
    assert 'http-equiv="refresh"' in page and "Checking the web" in page
    part = section(text(c.get(f"/p/{BREAD}")))
    assert BUTTON not in part and f"/p/{BREAD}/origin-check/{check_id}" in part
    assert c.post(f"/p/{BREAD}/origin-check", follow_redirects=False).headers["location"].endswith(f"/{check_id}")
    assert c.get(f"/p/0000000000002/origin-check/{check_id}").status_code == 404  # another product's


def test_failed_check_offers_retry(origin_client, session):
    c = origin_client()

    def broke(s):
        raise RuntimeError("down")

    c.state["claims"] = broke
    r = start(c)
    page = text(c.get(r.headers["location"]))
    assert "We couldn't finish the check" in page and f'action="/p/{BREAD}/origin-check"' in page
    assert BUTTON in section(text(c.get(f"/p/{BREAD}")))  # a failed check never counts


def test_limit_refusal_page(origin_client, monkeypatch):
    c = origin_client()
    monkeypatch.setenv("IB_ORIGIN_CHECKS_PER_CLIENT_PER_DAY", "0")
    get_settings.cache_clear()
    r = start(c)
    assert r.status_code == 429 and "origin" in r.text


def test_reviewed_claim_is_confirmed(origin_client, session):
    c = origin_client()
    start(c)
    set_status(session, "reviewed")
    part = section(text(c.get(f"/p/{BREAD}")))
    assert "Confirmed source" in part and REVIEWED in part and UNREVIEWED not in part
    assert 'class="pt pt-confirmed"' in part


def test_rejected_claim_hidden(origin_client, session):
    c = origin_client()
    start(c)
    set_status(session, "rejected")
    part = section(text(c.get(f"/p/{BREAD}")))
    assert QUOTE not in part and UNREVIEWED not in part
    assert BUTTON not in part  # closed inside the reuse window


def test_checked_none_sentence(origin_client, session):
    c = origin_client()
    c.state["claims"] = lambda s: []
    start(c)
    part = section(text(c.get(f"/p/{BREAD}")))
    assert f"We checked the web on {today()} and found no statement of where this comes from." in part
    assert BUTTON not in part
    session.execute(OriginCheck.__table__.update().values(created_at=datetime.now(UTC) - timedelta(days=31)))
    session.commit()
    part = section(text(c.get(f"/p/{BREAD}")))
    assert "We checked the web on" not in part and BUTTON in part  # the window ended


def test_no_button_when_claims_exist(origin_client, session):
    c = origin_client()
    start(c)
    session.execute(OriginCheck.__table__.update().values(created_at=datetime.now(UTC) - timedelta(days=90)))
    session.commit()
    part = section(text(c.get(f"/p/{BREAD}")))
    assert QUOTE in part and BUTTON not in part


def test_hostile_quote_escaped(origin_client):
    c = origin_client()
    evil = "<script>alert(1)</script> grown in Canada"
    c.state["claims"] = lambda s: [grown_flour(s, quote=evil)]
    start(c)
    html = c.get(f"/p/{BREAD}").text
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_claim_without_web_link_not_shown(origin_client):
    c = origin_client()
    c.state["claims"] = lambda s: [made(url="javascript:alert(1)"), made("Spain", "es", "Made in Spain.", "")]
    start(c)
    part = section(text(c.get(f"/p/{BREAD}")))
    assert "Italy" not in part and "Spain" not in part and "javascript:" not in part


def test_web_and_off_disagreement_shows_both(origin_client, off):  # noqa: F811
    off.patches[BREAD] = {"manufacturing_places": "United States"}
    c = origin_client()
    c.state["claims"] = lambda s: [made()]
    start(c)
    part = section(text(c.get(f"/p/{BREAD}")))
    assert "Made in:</strong> Italy" in part and "Made in:</strong> United States" in part
    assert UNREVIEWED in part and OFF_NOTE in part
    assert part.index("Italy") < part.index("United States")  # web points come first
