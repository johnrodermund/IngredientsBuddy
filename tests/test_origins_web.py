"""The "Where this comes from" section on product pages: stated places, generic regions, the map."""

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_scan import BREAD
from test_web import make_client, off  # noqa: F401  (fixtures)

from ingredientsbuddy.models import Product

OFF_NOTE = "from Open Food Facts, entered by volunteers; not verified by us"
NOTHING = "Neither the label data nor the maker says where this product or its ingredients come from."
GENERIC_NOTE = "Where these crops are usually grown. This product's may come from elsewhere."


def text(r):
    return r.text.replace("&#39;", "'")


def section(html):
    found = re.search(r'<section id="origins">(.*?)</section>', html, re.S)
    assert found, "no #origins section"
    return found.group(1)


def squash(s):
    return re.sub(r"\s+", " ", s)


def label(off, text_):  # noqa: F811
    off.patches[BREAD] = {**off.patches.get(BREAD, {}), "ingredients_text_en": text_, "ingredients_text": text_}


def test_section_with_off_places(make_client, off):  # noqa: F811
    off.patches[BREAD] = {"manufacturing_places": "Minnesota, United States"}
    html = squash(text(make_client().get(f"/p/{BREAD}")))
    part = section(html)
    for wanted in ("Where this comes from", "Stated for this product", "Made in", "Minnesota", "Most likely", OFF_NOTE):
        assert wanted in part, wanted
    assert "<svg" in part and 'role="img"' in part and "/static/map-world.svg" in part
    assert 'class="pt pt-most_likely"' in part
    # placed after the allergen check, before the comparison
    assert html.index('id="allergen-check"') < html.index('id="origins"') < html.index('id="comparison"')


def test_nothing_stated_sentence(make_client):
    part = squash(text(make_client().get(f"/p/{BREAD}")))
    assert NOTHING in section(part)
    assert "Stated for this product" not in section(part)


def test_generic_group_wording(make_client):
    part = section(squash(text(make_client().get(f"/p/{BREAD}"))))  # whole wheat flour: wheat
    assert 'class="pt pt-generic"' in part
    heading = "Typical growing regions (not about this product)"
    group = re.search(rf"<h3>{re.escape(heading)}</h3>(.*?{re.escape(GENERIC_NOTE)})", part, re.S)
    assert group, "no generic group"
    items = group.group(1)
    assert "Wheat (whole wheat flour)" in items
    assert '<span class="rating small">Generic</span>' in items


def test_nothing_at_all_no_map(make_client, off):  # noqa: F811
    label(off, "Water, salt, yeast.")
    part = section(squash(text(make_client().get(f"/p/{BREAD}"))))
    assert NOTHING in part
    assert 'href="/where-it-comes-from"' in part and "What the ratings mean" in part
    assert "<svg" not in part and "Typical growing regions" not in part


def test_usda_and_legacy_rows_render(session, make_client):  # noqa: F811
    session.add(Product(
        barcode="0077777777770", name="Usda Bread", ingredients_text="whole wheat flour, water, salt",
        off_categories=["en:cereals-and-potatoes", "en:breads"], fetched_at=datetime.now(UTC), source="usda",
    ))
    session.commit()
    client = make_client()
    r = client.get("/p/0077777777770")
    assert r.status_code == 200 and "Where this comes from" in r.text
    assert client.get(f"/p/{BREAD}").status_code == 200
    product = session.get(Product, BREAD)
    product.origins, product.manufacturing_places = None, None  # a row stored before the columns
    session.commit()
    r = client.get(f"/p/{BREAD}")
    assert r.status_code == 200 and NOTHING in squash(text(r))


def test_hostile_place_escaped(make_client, off):  # noqa: F811
    # "alert(1)" has a digit, so the place rules drop it (addresses); "alert(x)" is shown, escaped.
    off.patches[BREAD] = {"origins": "<script>alert(1)</script>; <script>alert(x)</script>"}
    html = make_client().get(f"/p/{BREAD}").text
    assert "<script>alert(1)" not in html and "<script>alert(x)" not in html
    part = section(html)
    assert "&lt;script&gt;alert(x)" in part and "not shown on the map" in part


def test_no_third_party_and_no_script_in_section(make_client, off):  # noqa: F811
    off.patches[BREAD] = {"origins": "<script>alert(x)</script>", "manufacturing_places": "Minnesota, United States"}
    part = section(make_client().get(f"/p/{BREAD}").text)
    assert "<svg" in part and "alert(x)" in part
    assert "http://" not in part and "https://" not in part and "<script" not in part


def test_legend_expected_unused(make_client):
    part = section(squash(text(make_client().get(f"/p/{BREAD}"))))
    legend_items = re.findall(r"<div><dt>(.*?)</div>", part)
    expected = [i for i in legend_items if "Expected" in i]
    assert len(expected) == 1 and "not used yet" in expected[0]
    assert sum("not used yet" in i for i in legend_items) == 1
    for name in ("Confirmed source", "Most likely", "Generic"):
        assert name in part


def test_no_check_button_when_off(make_client):
    html = make_client().get(f"/p/{BREAD}").text
    assert "Check where the ingredients come from" not in html


def test_markers_readable_on_a_phone(make_client, off):  # noqa: F811
    off.patches[BREAD] = {"manufacturing_places": "Minnesota, United States"}
    part = section(make_client().get(f"/p/{BREAD}").text)
    assert '<div class="origin-map-wrap">' in part
    marker = re.search(r'<g class="pt pt-most_likely">(.*?)</g>', part, re.S).group(1)
    assert 'r="12"' in marker and 'r="15"' in marker
    assert re.search(r'<text [^>]*font-size="14"[^>]*>1</text>', marker)


# -- the web branch, rendered directly (no web points are produced until the origin check lands) --


def render_section(points, checked_none_on=None):
    from jinja2 import Environment, FileSystemLoader

    from ingredientsbuddy.origins import RATING_HELP, RATING_LABELS, OriginSection
    from ingredientsbuddy.web import app as web

    env = Environment(loader=FileSystemLoader(Path(web.__file__).parent / "templates"), autoescape=True)
    env.filters.update(date=web._fmt_date, site=web._site)
    env.tests["web_url"] = web.is_web_url
    env.globals.update(rating_labels=RATING_LABELS, rating_help=RATING_HELP)
    return squash(env.get_template("_origins.html").render(
        origins=OriginSection(tuple(points), (), (), checked_none_on=checked_none_on)
    ))


def web_point(**kw):
    from ingredientsbuddy.origins import OriginPoint

    fields = dict(number=None, subject="Oats", place_name="Canada", place=None, rating="most_likely",
                  evidence="web", quote="Our oats are grown in Canada.", url="https://www.brandx.example/faq",
                  title=None, on=None)
    return OriginPoint(**{**fields, **kw})


def test_web_point_without_title_shows_host():
    html = render_section([web_point()])
    assert "None" not in html
    assert '<a href="https://www.brandx.example/faq" rel="noopener nofollow">brandx.example</a>' in html
    assert "unreviewed web check, not verified by us" in html


CHECKED_NONE = "We checked the web on Dec 1, 2026 and found no statement of where this comes from."


def test_checked_none_sentence_only_when_nothing_is_stated():
    from datetime import date

    from ingredientsbuddy.origins import OriginPoint

    assert CHECKED_NONE in render_section([], checked_none_on=date(2026, 12, 1))
    off_point = OriginPoint(None, "Made in", "Minnesota", None, "most_likely", "off")
    html = render_section([off_point], checked_none_on=date(2026, 12, 1))
    assert "Stated for this product" in html and "Minnesota" in html
    assert "We checked the web on" not in html


def test_web_point_without_quote_or_link_not_shown():
    for point in (web_point(quote=None), web_point(url=None), web_point(url="javascript:alert(1)")):
        html = render_section([point])
        assert "Canada" not in html and "unreviewed web check" not in html


# -- the explainer page ------------------------------------------------------------------------


def test_explainer_page(session, make_client):  # noqa: F811
    from ingredientsbuddy.models import Ingredient

    session.add(Ingredient(canonical_name="rolled oats", source_materials=["oats"], times_seen=4, status="ai"))
    session.commit()
    r = make_client().get("/where-it-comes-from")
    assert r.status_code == 200
    html = squash(text(r))
    for wanted in ("Confirmed source", "Most likely", "Expected", "Generic", "not used yet", "rolled oats"):
        assert wanted in html, wanted
    assert "<svg" in html and 'class="pt pt-generic"' in html and "/static/map-world.svg" in html
    assert re.search(r'<a href="https://[^"]+" rel="noopener">[^<]+\(\d{4}\)</a>', html)
    top = html[: html.index("<h2>")]
    assert "Every point on this page is a typical growing region" in top
    assert "says nothing about any one product" in top
    markers = re.findall(r'class="pt pt-([\w-]+)"', html)
    assert markers and set(markers) == {"generic"}


GROWING_DRAFT = "This table is a draft: its places and years have not yet been checked against the cited statistics."


@pytest.mark.parametrize("draft", [True, False])
def test_explainer_growing_draft_flag(session, make_client, monkeypatch, draft):  # noqa: F811
    from ingredientsbuddy import growing
    from ingredientsbuddy.models import Ingredient

    monkeypatch.setattr(growing, "DRAFT", draft)
    session.add(Ingredient(canonical_name="rolled oats", source_materials=["oats"], times_seen=4, status="ai"))
    session.commit()
    html = squash(text(make_client().get("/where-it-comes-from")))
    assert html.count(GROWING_DRAFT) == (1 if draft else 0)
    crops = html.index('<section class="top-crop">')
    if draft:
        assert html.index(GROWING_DRAFT) < crops
    stats = re.search(r"drawn from public production statistics([^<]*)", html)
    assert stats, "the data-source bullet"
    assert ("not yet been checked" in stats.group(1)) is draft


def test_explainer_empty_kb(make_client):  # noqa: F811
    r = make_client().get("/where-it-comes-from")
    assert r.status_code == 200
    assert "<svg" not in r.text and "No ingredient" in r.text


def test_footer_link(make_client):  # noqa: F811
    html = make_client().get("/").text
    assert 'href="/where-it-comes-from"' in html and "Where it comes from" in html
