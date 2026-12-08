"""The "Where this comes from" section on product pages: stated places, generic regions, the map."""

import re
from datetime import UTC, datetime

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
    assert "Typical growing regions (not about this product)" in part
    assert "Generic" in part and GENERIC_NOTE in part
    assert "Wheat (whole wheat flour)" in part
    assert 'class="pt pt-generic"' in part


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
    assert "Expected" in part and "not used yet" in part
    for name in ("Confirmed source", "Most likely", "Generic"):
        assert name in part


def test_no_check_button_when_off(make_client):
    html = make_client().get(f"/p/{BREAD}").text
    assert "Check where the ingredients come from" not in html
