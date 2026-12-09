"""Ingredient source lines on the product page, the source web check button, and its progress page."""

import re
from datetime import UTC, datetime, timedelta

import pytest
from fakes import FakeBudget, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_scan import BREAD, D, DRAFTS, make_deps
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import Ingredient, ProductIngredientSource, SourceCheck
from ingredientsbuddy.source_check import SourceClaim, SourceOutcome
from ingredientsbuddy.source_checks import run_check
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

STARCHES = ["corn", "wheat", "potato", "tapioca"]
LABEL = "Whole wheat flour, water, maltodextrin, modified starch (corn), sugar, yeast, salt."
SOURCE_DRAFTS = {
    **DRAFTS,
    "maltodextrin": D("maltodextrin", 4, "cosmetic", STARCHES, unclear=True),
    "modified starch": D("modified starch", 4, "cosmetic", STARCHES, unclear=True),
    "sugar": D("sugar", 3, "cosmetic", ["cane", "beet"], unclear=True),
}
UNREVIEWED = "unreviewed web check, not verified by us"
REVIEWED = "reviewed by us"
NO_CHANGE = "This does not change the allergen list above."
EVIL = "<script>alert(1)</script>"
FAQ = "https://brandx.example/faq"


def claim(session, name="maltodextrin", source="corn", quote="Our maltodextrin is made from corn.", url=FAQ,
          title="Brandx FAQ"):
    return SourceClaim(iid(session, name), source, quote, url, title)


@pytest.fixture
def source_client(make_client, off, session):  # noqa: F811
    """A client whose source checks run synchronously with a fake agent; .state["claims"] sets what it
    finds (a callable taking the session), .state["run"] = False leaves checks running."""
    off.patches[BREAD] = {"ingredients_text_en": LABEL, "ingredients_text": LABEL}
    state = {"claims": lambda s: [claim(s)], "launched": []}

    def agent(facts, scope):
        state["scope"] = scope
        return SourceOutcome(state["claims"](session), "Brandx says corn.", "fake", 1, 0.02)

    def launcher(check_id, agent_fn):
        state["launched"].append(check_id)
        if state.get("run", True):
            run_check(check_id, agent_fn)

    def build(**kw):
        make_client()  # adds the category average the scan needs
        deps = make_deps(FakeLLM(SOURCE_DRAFTS), FakeBudget())
        app = create_app(deps_override=deps, limiter=RateLimiter(100), source_agent=agent, source_launcher=launcher)
        c = TestClient(app, **kw)
        c.state = state
        return c

    return build


def iid(session, name) -> int:
    return session.scalars(select(Ingredient.id).where(Ingredient.canonical_name == name)).one()


def text(r):
    return r.text.replace("&#39;", "'")


def start(client, ingredient=""):
    client.get(f"/p/{BREAD}")
    return client.post(f"/p/{BREAD}/source-check", data={"ingredient": ingredient}, follow_redirects=False)


def start_for(client, session, name):
    """Start a check of one ingredient (scanned first, so its id exists)."""
    client.get(f"/p/{BREAD}")
    return start(client, ingredient=str(iid(session, name)))


def today():
    d = datetime.now(UTC)
    return f"{d:%b} {d.day}, {d.year}"


def lines(html):
    return re.findall(r'<div class="source-line">(.*?)</div>', html, re.S)


def squash(s):
    return re.sub(r"\s+", " ", s)


# -- the lines on the product page ------------------------------------------------------------


def test_label_line(source_client):
    html = squash(text(source_client().get(f"/p/{BREAD}")))
    assert "Source: corn (stated on the label)" in html


def test_open_lines_with_buttons(source_client, session):
    c = source_client()
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Source: could be corn, wheat, potato or tapioca. The label doesn't say." in html
    assert "Source: could be cane or beet. The label doesn't say." in html
    assert f'action="/p/{BREAD}/source-check"' in html
    assert f'name="ingredient" value="{iid(session, "maltodextrin")}"' in html
    assert f'name="ingredient" value="{iid(session, "sugar")}"' in html
    assert html.count(">Check the web for this ingredient's source</button>") == 2
    assert ">Check the web for all 2 unstated ingredient sources</button>" in html and 'name="ingredient" value=""' in html


def test_only_eligible_ingredients_get_a_line(source_client):
    found = lines(text(source_client().get(f"/p/{BREAD}")))
    assert len(found) == 3  # maltodextrin, modified starch, sugar; not flour, water, yeast, salt


def test_one_open_line_has_no_all_button(source_client, off):  # noqa: F811
    c = source_client()
    label = "Whole wheat flour, water, maltodextrin, sugar (cane), salt."
    off.patches[BREAD] = {"ingredients_text_en": label, "ingredients_text": label}
    html = text(c.get(f"/p/{BREAD}"))
    assert ">Check the web for this ingredient's source</button>" in html and "Check the web for all" not in html


def test_unreviewed_web_line(source_client):
    c = source_client()
    start(c)
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Source: corn, according to brandx.example" in html and UNREVIEWED in html
    assert "Our maltodextrin is made from corn." in html and f"(checked {today()})" in html
    assert f'<a href="{FAQ}" rel="noopener nofollow">Brandx FAQ</a>' in html
    assert NO_CHANGE in html  # maltodextrin could be wheat or corn: a source matters for allergens
    # sugar was covered by the same "all" check and nothing was found
    assert f"We checked the web on {today()} and found no statement." in html
    assert "Check the web" not in html  # nothing open any more


def test_reviewed_web_line(source_client, session):
    c = source_client()
    start(c)
    session.expire_all()
    row = session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "web")).one()
    row.status = "reviewed"
    session.commit()
    html = text(c.get(f"/p/{BREAD}"))
    assert REVIEWED in html and UNREVIEWED not in html


def test_web_line_without_allergen_bearing_sources_has_no_allergen_sentence(source_client):
    c = source_client()
    c.state["claims"] = lambda s: [claim(s, "sugar", "cane", "Made with cane sugar.")]
    start(c)
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Source: cane, according to brandx.example" in html and NO_CHANGE not in html


def test_web_claims_do_not_change_allergens(source_client, session):
    c = source_client()
    before = c.get(f"/p/{BREAD}").text
    allergens = re.search(r'<section id="allergens">.*?</section>', before, re.S).group(0)
    start(c)
    session.expire_all()
    for row in session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "web")):
        row.status = "reviewed"
    session.commit()
    after = c.get(f"/p/{BREAD}").text
    assert re.search(r'<section id="allergens">.*?</section>', after, re.S).group(0) == allergens


def test_closed_line_has_no_button(source_client, session):
    c = source_client()
    c.state["claims"] = lambda s: [claim(s), claim(s, "sugar", "cane", "Made with cane sugar.")]
    start(c)
    session.expire_all()
    for row in session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "web")):
        row.status = "rejected"
    session.commit()
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Source: could be corn, wheat, potato or tapioca. The label doesn't say." in html
    assert "Our maltodextrin is made from corn." not in html
    assert "Check the web" not in html and "found no statement" not in html


def test_running_check_links_to_progress(source_client):
    c = source_client()
    c.state["run"] = False
    loc = start(c).headers["location"]
    html = text(c.get(f"/p/{BREAD}"))
    assert f'href="{loc}"' in html and ">Check the web for this ingredient's source</button>" not in html


def test_cited_text_is_escaped(source_client):
    c = source_client()
    c.state["claims"] = lambda s: [claim(s, quote=f"corn {EVIL}", title=EVIL)]
    loc = start(c).headers["location"]
    for page in (c.get(loc).text, c.get(f"/p/{BREAD}").text):
        assert EVIL not in page and "&lt;script&gt;" in page


def test_only_http_urls_become_links(source_client):
    c = source_client()
    c.state["claims"] = lambda s: [claim(s, url="javascript:alert(1)")]
    loc = start(c).headers["location"]
    for page in (c.get(loc).text, c.get(f"/p/{BREAD}").text):
        assert 'href="javascript:' not in page and "Our maltodextrin is made from corn." in page


def test_no_lines_on_not_scored_page(source_client, off):  # noqa: F811
    c = source_client()
    off.patches[BREAD] = {"product_type": "petfood"}
    html = c.get(f"/p/{BREAD}").text
    assert "source-check" not in html and "source-line" not in html


# -- starting a check -------------------------------------------------------------------------


def test_start_redirects_to_progress(source_client, session):
    c = source_client()
    r = start_for(c, session, "maltodextrin")
    check = session.scalars(select(SourceCheck)).one()
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}/source-check/{check.id}"
    assert check.scope == iid(session, "maltodextrin") and c.state["launched"] == [check.id]
    assert [x.label_name for x in c.state["scope"]] == ["maltodextrin"]


def test_empty_ingredient_checks_all_open(source_client, session):
    c = source_client()
    start(c)
    assert session.scalars(select(SourceCheck)).one().scope is None
    assert [x.label_name for x in c.state["scope"]] == ["maltodextrin", "sugar"]


def test_reuse_redirects_without_a_new_row(source_client, session):
    c = source_client()
    first = start(c).headers["location"]
    again = start_for(c, session, "sugar")  # an "all" check answers one ingredient
    assert again.status_code == 303 and again.headers["location"] == first
    assert len(session.scalars(select(SourceCheck)).all()) == 1 and len(c.state["launched"]) == 1


def test_bad_ingredient_is_400(source_client, session):
    c = source_client()
    c.get(f"/p/{BREAD}")
    for value in (str(iid(session, "modified starch")), str(iid(session, "salt")), "999999", "abc"):
        r = c.post(f"/p/{BREAD}/source-check", data={"ingredient": value}, follow_redirects=False)
        assert r.status_code == 400, value
    assert session.scalars(select(SourceCheck)).all() == []


def test_limit_page(source_client, session, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_CLIENT_PER_DAY", "1")
    get_settings.cache_clear()
    c = source_client()
    start_for(c, session, "maltodextrin")
    r = start_for(c, session, "sugar")
    assert r.status_code == 429 and "web source checks" in r.text.lower()


# -- the off switch ---------------------------------------------------------------------------


def test_off_switch_hides_buttons_and_refuses_start(source_client, session, monkeypatch):
    from ingredientsbuddy.config import get_settings

    c = source_client()
    start_for(c, session, "maltodextrin")  # a web line from before the switch
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_DAY", "0")
    get_settings.cache_clear()
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Check the web" not in html
    assert "Source: corn (stated on the label)" in html and "Source: corn, according to brandx.example" in html
    assert "Source: could be cane or beet. The label doesn't say." in html
    r = c.post(f"/p/{BREAD}/source-check", data={"ingredient": ""}, follow_redirects=False)
    assert r.status_code == 404
    assert len(session.scalars(select(SourceCheck)).all()) == 1


# -- the progress page ------------------------------------------------------------------------


def test_running_page_refreshes(source_client):
    c = source_client()
    c.state["run"] = False
    html = text(c.get(start(c).headers["location"]))
    assert '<meta http-equiv="refresh" content="4">' in html and 'data-usual="60"' in html
    assert "usually under a minute" in html.lower()


def test_done_page_shows_lines_it_covered(source_client, session):
    c = source_client()
    html = squash(text(c.get(start_for(c, session, "maltodextrin").headers["location"])))
    assert '<meta http-equiv="refresh"' not in html
    assert "Source: corn, according to brandx.example" in html and UNREVIEWED in html
    assert NO_CHANGE not in html and "This check doesn't change our allergen list." in html  # no list above here
    assert "cane or beet" not in html and "stated on the label" not in html  # not covered


def test_failed_page_offers_retry(source_client, session):
    from ingredientsbuddy.db import session_scope

    c = source_client()
    loc = start_for(c, session, "maltodextrin").headers["location"]
    malto = iid(session, "maltodextrin")
    with session_scope() as s:
        s.scalars(select(SourceCheck)).one().status = "failed"
    html = text(c.get(loc))
    assert "We couldn't finish the check" in html and f'action="/p/{BREAD}/source-check"' in html
    assert f'name="ingredient" value="{malto}"' in html


def test_interrupted_check_is_failed_on_its_page(source_client, session):
    from ingredientsbuddy.db import session_scope

    c = source_client()
    c.state["run"] = False
    loc = start(c).headers["location"]
    with session_scope() as s:
        s.scalars(select(SourceCheck)).one().created_at = datetime.now(UTC) - timedelta(hours=1)
    assert "We couldn't finish the check" in text(c.get(loc))


def test_wrong_barcode_or_unknown_check_is_404(source_client, session):
    c = source_client()
    start(c)
    check = session.scalars(select(SourceCheck)).one()
    assert c.get(f"/p/0099999999990/source-check/{check.id}").status_code == 404
    assert c.get(f"/p/{BREAD}/source-check/{check.id + 1000}").status_code == 404


def test_all_button_does_not_re_ask_a_closed_ingredient(source_client, session, off):  # noqa: F811
    c = source_client()
    label = "Whole wheat flour, water, maltodextrin, modified starch, sugar, yeast, salt."
    off.patches[BREAD] = {"ingredients_text_en": label, "ingredients_text": label}
    start_for(c, session, "maltodextrin")
    session.expire_all()
    for row in session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "web")):
        row.status = "rejected"
    session.commit()
    html = text(c.get(f"/p/{BREAD}"))
    assert ">Check the web for all 2 unstated ingredient sources</button>" in html
    c.state["claims"] = lambda s: []
    r = start(c)
    assert r.status_code == 303 and len(c.state["launched"]) == 2
    assert [x.label_name for x in c.state["scope"]] == ["modified starch", "sugar"]
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert html.count("We checked the web on") == 2  # modified starch and sugar; maltodextrin stays closed
    assert "Check the web" not in html
    r = start(c)  # nothing open now: back to the product page, no new check
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}" and len(c.state["launched"]) == 2


# -- review fixes -----------------------------------------------------------------------------


def test_malformed_citation_url_does_not_break_pages(source_client):
    c = source_client()
    c.state["claims"] = lambda s: [claim(s, url="http://[bad")]
    loc = start(c).headers["location"]
    for r in (c.get(loc), c.get(f"/p/{BREAD}")):
        assert r.status_code == 200
        assert "Our maltodextrin is made from corn." in r.text and 'href="http://[bad' not in r.text


def test_done_page_has_no_wait_panel_without_a_button(source_client, session, monkeypatch):
    from ingredientsbuddy.config import get_settings

    c = source_client()
    loc = start_for(c, session, "maltodextrin").headers["location"]  # covered line is now web: no button
    assert 'id="source-check-wait"' not in c.get(loc).text
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_DAY", "0")
    get_settings.cache_clear()
    assert 'id="source-check-wait"' not in c.get(loc).text


def test_failed_page_hides_retry_when_checks_are_off(source_client, session, monkeypatch):
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.db import session_scope

    c = source_client()
    loc = start_for(c, session, "maltodextrin").headers["location"]
    with session_scope() as s:
        s.scalars(select(SourceCheck)).one().status = "failed"
    monkeypatch.setenv("IB_SOURCE_CHECKS_PER_DAY", "0")
    get_settings.cache_clear()
    html = text(c.get(loc))
    assert "We couldn't finish the check" in html and f'action="/p/{BREAD}/source-check"' not in html


def test_expired_no_statement_line_gets_its_button_back(source_client, session):
    from ingredientsbuddy.db import session_scope

    c = source_client()
    start(c)  # corn found for maltodextrin, nothing for sugar
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "found no statement" in html and "Check the web" not in html
    old = datetime.now(UTC) - timedelta(days=31)
    with session_scope() as s:
        check = s.scalars(select(SourceCheck)).one()
        check.created_at = check.finished_at = old
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "found no statement" not in html and html.count(">Check the web for this ingredient's source</button>") == 1
    assert f'name="ingredient" value="{iid(session, "sugar")}"' in html
    assert "Source: corn, according to brandx.example" in html  # a web line keeps its claims


# -- final review fixes -----------------------------------------------------------------------


def test_score_anyway_page_has_no_source_lines_or_buttons(source_client, off):  # noqa: F811
    """F2: a provisional score-anyway result has no stored result to check against: no lines, no
    "Check the web" buttons, no wait panel (a button there led to a bare 400)."""
    c = source_client()
    off.patches[BREAD] = {"ingredients_text_en": LABEL, "ingredients_text": LABEL, "product_type": "petfood"}
    c.get(f"/p/{BREAD}")
    r = c.post(f"/p/{BREAD}/score-anyway", data={"note": "it's bread"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}?anyway=1"
    html = text(c.get(r.headers["location"]))
    assert "Shown at your request" in html  # the provisional result page
    assert "Check the web" not in html and 'id="source-check-wait"' not in html
    assert "source-line" not in html and "source-check" not in html


def _edit_ingredient(name, **values):
    from ingredientsbuddy.db import session_scope

    with session_scope() as s:
        ing = s.scalars(select(Ingredient).where(Ingredient.canonical_name == name)).one()
        for k, v in values.items():
            setattr(ing, k, v)


def _review_all(session):
    session.expire_all()
    for row in session.scalars(select(ProductIngredientSource).where(ProductIngredientSource.evidence == "web")):
        row.status = "reviewed"
    session.commit()


def test_web_claim_for_a_source_no_longer_listed_is_not_shown(source_client, session):
    """F3: the owner drops a source from the ingredient; a reviewed claim naming it stops showing,
    the claim that still names a listed source stays."""
    c = source_client()
    c.state["claims"] = lambda s: [claim(s), claim(s, source="wheat", quote="Some batches use wheat.")]
    start_for(c, session, "maltodextrin")
    _review_all(session)
    assert "Source: corn or wheat, according to brandx.example" in squash(text(c.get(f"/p/{BREAD}")))
    _edit_ingredient("maltodextrin", source_materials=["wheat", "potato", "tapioca"])
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "Source: wheat, according to brandx.example" in html
    assert "Our maltodextrin is made from corn." not in html and "Some batches use wheat." in html


def test_web_line_whose_claims_are_all_outdated_falls_back(source_client, session):
    """F3: every claim names a source no longer listed: no empty web line; it reads as a check that
    found nothing (inside the reuse window), and opens again once that window ends."""
    from ingredientsbuddy.db import session_scope

    c = source_client()
    start_for(c, session, "maltodextrin")
    _review_all(session)
    _edit_ingredient("maltodextrin", source_materials=["wheat", "potato", "tapioca"])
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "according to" not in html and "Our maltodextrin is made from corn." not in html
    assert f"We checked the web on {today()} and found no statement." in html
    old = datetime.now(UTC) - timedelta(days=31)
    with session_scope() as s:
        check = s.scalars(select(SourceCheck)).one()
        check.created_at = check.finished_at = old
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "found no statement" not in html
    assert f'name="ingredient" value="{iid(session, "maltodextrin")}"' in html


def test_web_claim_for_an_ingredient_no_longer_eligible_is_not_shown(source_client, session):
    """F3: the owner settles the ingredient's source (no longer unclear): its web claims stop showing."""
    c = source_client()
    start_for(c, session, "maltodextrin")
    _review_all(session)
    _edit_ingredient("maltodextrin", source_unclear=False)
    html = squash(text(c.get(f"/p/{BREAD}")))
    assert "according to brandx.example" not in html and "Our maltodextrin is made from corn." not in html


def test_crashed_check_gets_its_button_back_on_the_product_page(source_client, session):
    """F4: a check left running past the stale window is swept on the product page itself, so its
    button comes back without anyone opening the check page."""
    from ingredientsbuddy.db import session_scope

    c = source_client()
    c.state["run"] = False
    start_for(c, session, "maltodextrin")
    with session_scope() as s:
        s.scalars(select(SourceCheck)).one().created_at = datetime.now(UTC) - timedelta(hours=1)
    html = text(c.get(f"/p/{BREAD}"))
    assert "A web check is running" not in html
    assert f'name="ingredient" value="{iid(session, "maltodextrin")}"' in html
    session.expire_all()
    assert session.scalars(select(SourceCheck)).one().status == "failed"
