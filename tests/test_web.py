import json
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx
from fakes import FakeBudget, FakeLLM
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_scan import BREAD, DRAFTS, make_deps

from ingredientsbuddy.llm import LLMUnavailable
from ingredientsbuddy.models import CategoryAverage, Ingredient, Product
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://world.openfoodfacts.org/api/v2/product/{}.json"


def bread_json(**patch):
    data = json.loads((FIXTURES / "off_bread.json").read_text())
    data["product"].update(patch)
    return data


@pytest.fixture
def off():
    """OFF mock: every barcode is the bread fixture unless patched via off.patches[barcode]."""
    patches: dict[str, dict] = {}

    def answer(request):
        code = request.url.path.rsplit("/", 1)[1].removesuffix(".json")
        if code == "0000000000017":
            return httpx.Response(404, json={"status": 0})
        if code == "0000000000024":
            return httpx.Response(503)
        return httpx.Response(200, json=bread_json(**patches.get(code, {})))

    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=r"https://world\.openfoodfacts\.org/api/v2/product/\d+\.json").mock(
            side_effect=answer
        )
        router.patches = patches
        yield router


@pytest.fixture
def make_client(session, off):
    session.add(
        CategoryAverage(
            category_tag="en:sandwich-breads",
            label="Sandwich breads",
            product_count=50,
            stats={"sugars": {"mean": 4.5, "median": 4.0, "n": 50}, "sodium": {"mean": 0.45, "median": 0.4, "n": 50},
                   "fiber": {"mean": 3.0, "median": 3.0, "n": 50}},
        )
    )
    session.commit()

    def build(per_minute=100):
        deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
        app = create_app(deps_override=deps, limiter=RateLimiter(per_minute))
        return TestClient(app)

    return build


@pytest.fixture
def client(make_client):
    return make_client()


def test_result_page_shows_both_scores_and_attribution(client):
    html = client.get(f"/p/{BREAD}").text
    assert "SAS 2" in html and "NOVA 4" in html
    assert "Product data: Open Food Facts (ODbL)" in html
    assert re.search(r"Data last checked [A-Z][a-z]{2} \d{1,2}, \d{4}", html)
    for href in ("/how-we-score", "/definitions", "/open-data"):
        assert f'href="{href}"' in html


def test_unreviewed_label_shown(client):
    html = client.get(f"/p/{BREAD}").text
    assert "not yet expert-reviewed" in html
    assert "<details" in html


def test_reviewed_label_and_pending_research(session, make_client):
    client = make_client()
    client.get(f"/p/{BREAD}")
    flour = session.scalars(select(Ingredient).where(Ingredient.canonical_name == "yeast")).one()
    flour.status = "reviewed"
    session.commit()
    session.execute(Product.__table__.update().values(result=None))  # force a rebuild
    session.commit()
    html = client.get(f"/p/{BREAD}").text
    assert re.search(r">\s*reviewed\s*<", html)

    unavailable = FakeLLM({}, unavailable=True)
    deps = make_deps(unavailable, FakeBudget(allow=False))
    session.execute(Ingredient.__table__.delete())
    session.execute(Product.__table__.update().values(result=None))
    session.commit()
    html = TestClient(create_app(deps_override=deps, limiter=RateLimiter(100))).get(
        f"/p/{BREAD}"
    ).text
    assert "pending research" in html and "Score withheld" in html


def test_estimated_nova_label(session, off, make_client):
    off.patches["0099999999995"] = dict(nova_group=None)
    html = make_client().get("/p/0099999999995").text
    assert "NOVA (estimated)" in html


def test_no_comparison_message(session, off, make_client):
    off.patches["0088888888884"] = dict(nutriments={})
    html = make_client().get("/p/0088888888884").text
    assert "No comparison available for this product" in html


def test_comparison_rendered(client):
    html = client.get(f"/p/{BREAD}").text
    assert "Compared with other sandwich breads" in html
    assert "median" in html


def test_missing_nutrient_noted(session, off, make_client):
    off.patches["0066666666660"] = dict(nutriments={"sugars_100g": 4.0, "sodium_100g": 0.4})
    html = make_client().get("/p/0066666666660").text
    assert "Fiber: not on record for this product" in html


def test_not_found_page_is_200_with_off_link(client):
    r = client.get("/p/0000000000017")
    assert r.status_code == 200 and "openfoodfacts.org" in r.text and "0000000000017" in r.text


def test_invalid_barcode_page_is_200(client):
    r = client.get("/p/abc")
    assert r.status_code == 200 and "barcode" in r.text.lower()


def test_off_down_is_503_page(client):
    r = client.get("/p/0000000000024")
    assert r.status_code == 503
    assert "Open Food Facts isn't responding right now" in r.text.replace("&#39;", "'")


def test_allergens_section_rendered(client):
    html = client.get(f"/p/{BREAD}").text
    assert "Common allergens" in html and "always check the package" in html
    section = re.search(r'<section id="allergens".*?</section>', html, re.S).group(0)
    assert "Contains" in section and "May contain" in section
    assert "Not found in listed ingredients" in section
    assert "wheat" in section.lower()
    assert not re.search(r"\bsafe\b", section, re.I)


def test_unchecked_allergens_listed(session, make_client):
    deps = make_deps(FakeLLM({}, unavailable=True), FakeBudget(allow=False))
    html = TestClient(create_app(deps_override=deps, limiter=RateLimiter(100))).get(
        f"/p/{BREAD}"
    ).text
    section = re.search(r'<section id="allergens".*?</section>', html, re.S).group(0)
    may = re.search(r'<p class="allergen may">.*?</p>', section, re.S).group(0)
    assert "Source unknown:" in may and "whole wheat flour" in may
    assert "(could contain any allergen)" in may
    assert not re.search(r"May contain:</strong>\s*none", section)
    assert "Not found in the ingredients we could check" in section
    assert "Not found in listed ingredients" not in section
    assert not re.search(r"\bsafe\b", section, re.I)


def test_fully_checked_product_keeps_plain_not_found_title(client):
    section = re.search(r'<section id="allergens".*?</section>', client.get(f"/p/{BREAD}").text, re.S).group(0)
    assert "Not found in listed ingredients" in section and "Source unknown" not in section


def test_no_local_storage(client):
    html = client.get(f"/p/{BREAD}").text
    assert "localStorage" not in html
    js = client.get("/static/scan.js").text
    assert "localStorage" not in js and "sessionStorage" not in js


def test_product_text_is_escaped(session, off, make_client):
    off.patches["0077777777773"] = dict(product_name="<script>alert(1)</script>")
    html = make_client().get("/p/0077777777773").text
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html


def test_rate_limit_only_on_new_scans(make_client):
    client = make_client(per_minute=2)
    assert client.get(f"/p/{BREAD}").status_code == 200  # new 1
    assert client.get("/p/0011111111114").status_code == 200  # new 2
    r = client.get("/p/0022222222223")  # new 3
    assert r.status_code == 429 and "Too many new scans, try again in a minute" in r.text
    for _ in range(5):  # cached barcodes are unlimited
        assert client.get(f"/p/{BREAD}").status_code == 200


def test_rate_limit_keyed_by_forwarded_for(make_client):
    client = make_client(per_minute=1)
    a, b = {"X-Forwarded-For": "1.1.1.1, 10.0.0.1"}, {"X-Forwarded-For": "2.2.2.2"}
    assert client.get("/p/0011111111114", headers=a).status_code == 200
    assert client.get("/p/0022222222223", headers=a).status_code == 429
    assert client.get("/p/0022222222223", headers=b).status_code == 200


def test_corrupt_stored_result_is_rebuilt(session, client):
    client.get(f"/p/{BREAD}")
    session.execute(Product.__table__.update().values(result={"garbage": True}))
    session.commit()
    r = client.get(f"/p/{BREAD}")
    assert r.status_code == 200 and "SAS 2" in r.text


def test_recent_lists_products_without_people(session, client):
    client.get(f"/p/{BREAD}")
    r = client.get("/recent")
    assert r.status_code == 200 and "100% Whole Wheat Bread" in r.text
    assert f"/p/{BREAD}" in r.text
    assert "testclient" not in r.text.lower()


def test_recent_orders_newest_first_and_pages(session, make_client):
    client = make_client()
    now = datetime(2026, 11, 25, tzinfo=UTC)
    client.get(f"/p/{BREAD}")
    base = session.get(Product, BREAD)
    for i in range(35):
        session.add(
            Product(
                barcode=f"9{i:012d}",
                name=f"Item {i:02d}",
                result=base.result,
                last_scanned_at=now.replace(day=1 + i % 20, hour=i % 24),
            )
        )
    session.commit()
    first = client.get("/recent").text
    assert len(re.findall(r'class="card"', first)) == 30
    assert "page=2" in first
    second = client.get("/recent?page=2").text
    assert len(re.findall(r'class="card"', second)) == 6


def test_how_we_score_shows_rules_version(client):
    html = client.get("/how-we-score").text
    assert "2026-11-26.3" in html
    assert "Synthesised" in html and "1.5" in html and "phosphoric acid" in html
    assert "1 / (p + 1)" in html and "&times;0.25" in html and "shares its parent" in html


def test_result_page_discloses_the_calculation(client):
    html = client.get(f"/p/{BREAD}").text
    calc = re.search(r'<details class="calc">.*?</details>', html, re.S).group(0)
    assert "How this score was calculated" in calc
    assert re.search(r"Raw score[^<]*<strong>0\.\d+</strong>", calc)
    assert "whole wheat flour" in calc and "1 / (p + 1)" in calc


def test_role_override_shown_with_reason(session, off, make_client):
    off.patches["0049000028911"] = dict(
        categories_hierarchy=["en:beverages", "en:sodas"],
        ingredients_text="carbonated water, phosphoric acid", ingredients_text_en="carbonated water, phosphoric acid",
    )
    html = make_client().get("/p/0049000028911").text
    assert "cosmetic (sodas rule)" in html


def test_definitions_rendered_from_markdown(client):
    html = client.get("/definitions").text
    assert "Ultra-processed" in html and "Owner to write." not in html
    assert html.count("doi.org/") >= 4 and "21 CFR 101.4" in html  # referenced, per the spec


def test_ingredient_page(session, client):
    client.get(f"/p/{BREAD}")
    ing = session.scalars(select(Ingredient).where(Ingredient.canonical_name == "yeast")).one()
    r = client.get(f"/ingredient/{ing.id}")
    assert r.status_code == 200 and "yeast" in r.text
    assert client.get("/ingredient/99999").status_code == 404


def test_home_and_healthz_and_scan_form(client):
    home = client.get("/").text
    assert 'action="/scan"' in home and "scan.js" in home
    assert client.get("/healthz").json() == {"ok": True}
    r = client.get("/scan?code=0012345678905", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/0012345678905"
    assert client.get("/scan?code=", follow_redirects=False).headers["location"] == "/"


def test_open_data(client):
    html = client.get("/open-data").text
    assert "ODbL" in html
    assert "version: " in client.get("/open-data/rules.yaml").text
    assert isinstance(client.get("/open-data/ingredients.json").json()["ingredients"], list)
    assert "categories" in client.get("/open-data/category-averages.json").json()


def test_static_assets_served(client):
    assert client.get("/static/app.css").status_code == 200
    wasm = client.get("/static/vendor/barcode-detector/zxing_reader.wasm")
    assert wasm.status_code == 200 and wasm.headers["content-type"] == "application/wasm"


def test_ratelimiter_sliding_window():
    t = [0.0]
    rl = RateLimiter(2, clock=lambda: t[0])
    assert rl.allow("a") and rl.allow("a") and not rl.allow("a")
    assert rl.allow("b")
    t[0] = 61.0
    assert rl.allow("a")


def test_default_llm_without_api_key_raises_unavailable(monkeypatch):
    from ingredientsbuddy.web.app import UnavailableLLM

    with pytest.raises(LLMUnavailable):
        UnavailableLLM().research("x")
    with pytest.raises(LLMUnavailable):
        UnavailableLLM().same_ingredient("x", "y")


NON_FOOD_COPY = "This doesn't look like a food for people, so we don't score it."


def test_non_food_page_shows_copy_and_no_claims(off, make_client):
    off.patches[BREAD] = {"product_type": "petfood"}
    r = make_client().get(f"/p/{BREAD}")
    html = r.text.replace("&#39;", "'")
    assert r.status_code == 200 and NON_FOOD_COPY in html
    for banned in ("Ours", "NOVA", "llergen", "Data last checked", "contains", "not found in listed"):
        assert banned not in html


def test_invalid_barcode_does_not_use_a_rate_limit_slot(make_client):
    client = make_client(per_minute=1)
    for _ in range(5):
        r = client.get("/p/not-a-barcode")
        assert r.status_code == 200 and "barcode" in r.text.lower()
    assert client.get("/p/0011111111114").status_code == 200  # the one slot is still free
    assert client.get("/p/0022222222223").status_code == 429


def test_truncated_list_note_is_on_the_page(off, make_client):
    text = ", ".join(["water"] * 160)
    off.patches[BREAD] = {"ingredients_text_en": text, "ingredients_text": text}
    assert "ingredient list truncated" in make_client().get(f"/p/{BREAD}").text


def test_non_food_after_scoring_leaves_recent(off, make_client):
    client = make_client()
    assert BREAD in client.get("/recent").text or client.get(f"/p/{BREAD}").status_code == 200
    assert BREAD in client.get("/recent").text
    off.patches[BREAD] = {"product_type": "petfood"}
    from ingredientsbuddy.db import session_scope
    with session_scope() as s:
        s.get(Product, BREAD).product_type = "petfood"
    assert NON_FOOD_COPY in client.get(f"/p/{BREAD}").text.replace("&#39;", "'")
    assert BREAD not in client.get("/recent").text


# --- Task 17: SAS name, short labels, product image, page order -----------------------


def _text(html):
    from html import unescape

    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def test_short_label_rendered_after_the_name(session, off, make_client):
    off.patches["0077777777770"] = dict(ingredients_text_en="aspartame, water", ingredients_text="aspartame, water")
    html = make_client().get("/p/0077777777770").text
    assert "aspartame — artificial sweetener" in _text(html)
    # The owner kept the dropdown: the name is not a link and the full-record link stays inside it.
    assert re.search(r'<span class="iname">aspartame', html)
    assert not re.search(r'<a [^>]*>\s*aspartame', html)
    assert "Full record for aspartame" in html


def test_row_without_a_label_shows_nothing_extra(session, off, make_client):
    client = make_client()
    client.get(f"/p/{BREAD}")
    session.execute(Ingredient.__table__.update().values(short_label=None))
    session.execute(Product.__table__.update().values(result=None))
    session.commit()
    html = client.get(f"/p/{BREAD}").text
    assert "—" not in _text(html).split("Ingredients", 1)[1].split("Common allergens")[0]


def test_sections_are_ingredients_then_allergens_then_comparison(client):
    html = client.get(f"/p/{BREAD}").text
    pos = [html.index(f'id="{s}"') for s in ("ingredients", "allergens", "comparison")]
    assert pos == sorted(pos)
    assert html.index('class="calc"') < pos[0]
    assert pos[2] < html.index("Data last checked")


def test_header_names_sas_and_never_ours(client):
    html = client.get(f"/p/{BREAD}").text
    header = _text(html.split('id="ingredients"')[0])
    assert "SAS 2 · NOVA 4" in header
    assert "SAS (Steps Away from Source)" in header
    assert "Ours" not in html and "our score" not in html.lower()


def test_recent_how_we_score_and_definitions_explain_sas(client):
    client.get(f"/p/{BREAD}")
    recent = client.get("/recent").text
    assert "SAS (Steps Away from Source)" in recent and "SAS 2" in recent and "Ours" not in recent
    for path in ("/how-we-score", "/definitions"):
        html = client.get(path).text
        assert "SAS (Steps Away from Source)" in html, path
        assert "Ours" not in html and "our score" not in html.lower(), path


ALLOWED_IMG = "https://images.openfoodfacts.org/images/products/001/234/567/8905/front_en.3.200.jpg"


def test_product_image_rendered_for_an_allowed_off_host(session, off, make_client):
    off.patches["0066666666666"] = dict(image_front_small_url=ALLOWED_IMG)
    html = make_client().get("/p/0066666666666").text
    img = re.search(r"<img [^>]*>", html).group(0)
    assert f'src="{ALLOWED_IMG}"' in img and 'loading="lazy"' in img and 'alt=""' in img
    assert "Image: Open Food Facts contributors (CC BY-SA)" in html


def test_product_image_falls_back_to_the_full_front_image(session, off, make_client):
    url = "https://static.openfoodfacts.org/images/products/front.jpg"
    off.patches["0055555555559"] = dict(image_front_small_url=None, image_front_url=url)
    assert f'src="{url}"' in make_client().get("/p/0055555555559").text


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "http://images.openfoodfacts.org/images/products/front.jpg",
        "https://evil.example/images/products/front.jpg",
        "https://images.openfoodfacts.org.evil.example/front.jpg",
        "https://user@images.openfoodfacts.org/front.jpg",
        "https://images.openfoodfacts.org/front.jpg",
        "https://images.openfoodfacts.org/front.jpg",
        "",
    ],
)
def test_disallowed_product_image_is_dropped(session, off, make_client, url):
    off.patches["0044444444442"] = dict(image_front_small_url=url, image_front_url=None)
    html = make_client().get("/p/0044444444442").text
    assert "<img" not in html and "Image: Open Food Facts contributors" not in html


def test_no_safe_wording_in_the_allergen_section(client):
    html = client.get(f"/p/{BREAD}").text
    section = html.split('id="allergens"')[1].split("</section>")[0]
    assert "safe" not in section.lower()


# --- fix round 1: R32 provisional / withheld in the scorebox, backfilled labels, home ---


def _scorebox(html):
    return _text(html.split('class="scorebox"')[1].split("</section>")[0])


def test_provisional_marker_in_the_scorebox(session, make_client, monkeypatch):
    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.scan import PROVISIONAL_NOTE

    monkeypatch.setenv("IB_SCAN_MAX_NEW_RESEARCH", "3")  # bread has 5 new ingredients
    get_settings.cache_clear()
    html = make_client().get(f"/p/{BREAD}").text
    box = _scorebox(html)
    assert re.search(r"SAS \d \(provisional\)", box)
    assert PROVISIONAL_NOTE in box
    assert html.count(PROVISIONAL_NOTE) == 1  # not repeated at the bottom


def test_withheld_message_in_the_scorebox(session, make_client):
    from ingredientsbuddy.scan import WITHHELD_NOTE

    deps = make_deps(FakeLLM({}, unavailable=True), FakeBudget(allow=False))
    html = TestClient(create_app(deps_override=deps, limiter=RateLimiter(100))).get(f"/p/{BREAD}").text
    box = _scorebox(html)
    assert "Score withheld" in box and WITHHELD_NOTE in box
    assert html.count(WITHHELD_NOTE) == 1  # not repeated at the bottom


def test_complete_score_has_no_provisional_marker(client):
    assert "(provisional)" not in _scorebox(client.get(f"/p/{BREAD}").text)


def test_home_names_sas(client):
    html = client.get("/").text
    assert "SAS (Steps Away from Source)" in html and "Our 1" not in html


def test_backfill_rescores_so_the_product_stays_listed(session, make_client):
    from fakes import FakeEmbedder

    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.knowledge import KnowledgeBase
    from ingredientsbuddy.scan import rescore_products_with

    client = make_client()
    client.get(f"/p/{BREAD}")
    session.execute(Ingredient.__table__.update().values(short_label=None))
    session.execute(Product.__table__.update().values(result=None))
    session.commit()
    client.get(f"/p/{BREAD}")  # cached again, without labels
    deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
    kb = KnowledgeBase(session, FakeEmbedder(), FakeLLM(), FakeBudget(), get_settings())
    assert kb.backfill_labels(50, rescore=lambda iid: rescore_products_with(session, deps, iid)) > 0
    session.expire_all()
    product = session.get(Product, BREAD)
    assert product.result is not None
    assert any(i["info"]["short_label"] == "salt label" for i in product.result["items"])
    assert f"/p/{BREAD}" in client.get("/recent").text
    assert "salt — salt label" in _text(client.get(f"/p/{BREAD}").text)


def test_ingredient_page_shows_possible_allergens_and_unchecked_links(session, client):
    client.get(f"/p/{BREAD}")
    ing = session.scalars(select(Ingredient).where(Ingredient.canonical_name == "yeast")).one()
    ing.allergens = ["milk"]
    ing.allergens_possible = ["soybeans", "eggs"]
    ing.references = [
        {"title": "21 CFR 184.1983", "url": "https://www.ecfr.gov/current/title-21/section-184.1983",
         "check": "unverified-structural"},
        {"title": "FDA page", "url": "https://www.fda.gov/x", "check": "verified"},
    ]
    session.commit()
    html = client.get(f"/ingredient/{ing.id}").text
    assert "Allergen sources</dt><dd>Milk" in html  # M8: labels, not raw keys
    assert "Possible allergen sources</dt><dd>Soybeans, Eggs" in html
    assert html.count("link not checked") == 1


def test_ingredient_page_shows_allergen_labels_not_keys(session, client):
    client.get(f"/p/{BREAD}")
    ing = session.scalars(select(Ingredient).where(Ingredient.canonical_name == "yeast")).one()
    ing.allergens, ing.allergens_possible = ["tree_nuts"], ["Legacy Term"]
    session.commit()
    html = client.get(f"/ingredient/{ing.id}").text
    assert "<dd>Tree nuts</dd>" in html and "tree_nuts" not in html
    assert "<dd>Legacy Term</dd>" in html  # a value stored before M8 is still shown, never dropped


def test_truncated_list_switches_the_not_found_heading(session, off, make_client):
    text = ", ".join(["water"] * 160) + ", natural flavor"
    off.patches[BREAD] = {"ingredients_text": text, "ingredients_text_en": text,
                          "allergens_tags": [], "traces_tags": []}
    html = make_client().get(f"/p/{BREAD}").text
    assert "items past 150 (not checked)" in html
    assert "Not found in the ingredients we could check" in html


# --- M3: anti-framing and HSTS headers on every page (admin included) ---------------------------


@pytest.mark.parametrize("path", ["/", "/healthz", "/admin"])
def test_pages_cannot_be_framed_and_ask_for_https(client, path):
    r = client.get(path)
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["content-security-policy"] == "frame-ancestors 'none'"  # nothing that could block the scanner
    assert "strict-transport-security" not in r.headers  # local http: never pin localhost to https


def test_hsts_only_for_the_real_site_over_https(client, monkeypatch):
    from ingredientsbuddy.config import get_settings

    monkeypatch.setenv("IB_SITE_URL", "https://ib.example.org")
    get_settings.cache_clear()
    try:
        real = client.get("/healthz", headers={"host": "ib.example.org", "x-forwarded-proto": "https"})
        assert real.headers["strict-transport-security"].startswith("max-age=")
        plain = client.get("/healthz", headers={"host": "ib.example.org", "x-forwarded-proto": "http"})
        assert "strict-transport-security" not in plain.headers
        other = client.get("/healthz", headers={"host": "localhost", "x-forwarded-proto": "https"})
        assert "strict-transport-security" not in other.headers
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


# --- USDA credit (Task 4) ---


def _usda_product(session, barcode="0077777777770", source="usda"):
    from datetime import UTC, datetime

    session.add(
        Product(
            barcode=barcode,
            name="Usda Bread",
            ingredients_text="whole wheat flour, water, salt",
            off_categories=["en:cereals-and-potatoes", "en:breads"],
            fetched_at=datetime.now(UTC),
            source=source,
        )
    )
    session.commit()
    return barcode


def test_result_credits_usda(session, make_client):
    code = _usda_product(session)
    html = make_client().get(f"/p/{code}").text
    assert "Product data from USDA FoodData Central" in html
    assert "Open Food Facts contributors (CC BY-SA)" not in html


def test_result_credits_both_for_filled_product(session, make_client):
    code = _usda_product(session, source="off+usda")
    html = make_client().get(f"/p/{code}").text
    assert "Product data from Open Food Facts and USDA FoodData Central" in html


def test_result_off_only_names_off(client):
    html = client.get(f"/p/{BREAD}").text
    assert "Product data from Open Food Facts" in html
    assert "Product data from USDA" not in html
    assert "and USDA FoodData Central" not in html


def test_footer_credits_usda(client):
    html = client.get("/").text
    assert "Product data: USDA FoodData Central (public domain)" in html
    assert 'href="https://fdc.nal.usda.gov/"' in html


def test_open_data_page_credits_usda(client):
    html = client.get("/open-data").text
    assert "USDA FoodData Central</a>, which is in the public domain" in html


def test_not_found_mentions_usda_when_enabled(session, off, make_client):
    from dataclasses import replace as dc_replace

    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.fdc import FDC_SEARCH_URL, FdcClient

    off.get(FDC_SEARCH_URL).mock(return_value=httpx.Response(200, json={"foods": []}))
    deps = make_deps(FakeLLM(DRAFTS), FakeBudget())
    deps = dc_replace(
        deps, fdc=FdcClient(get_settings().model_copy(update={"fdc_api_key": "test-key"}))
    )
    html = TestClient(create_app(deps_override=deps, limiter=RateLimiter(100))).get(
        "/p/0000000000017"
    ).text
    assert "or USDA FoodData Central" in html


def test_not_found_without_fdc_names_only_off(client):
    assert "USDA FoodData Central yet" not in client.get("/p/0000000000017").text


def allergen_summary(html):
    m = re.search(r'<p class="allergen-summary">.*?</p>', html, re.S)
    import html as html_lib

    text = html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(0))).replace(" ", " ") if m else ""
    return re.sub(r"\s+", " ", text).strip()


def test_allergen_summary_sits_between_score_and_ingredients(client):
    html = client.get(f"/p/{BREAD}").text
    summary = allergen_summary(html)
    assert summary and "Contains: wheat" in summary
    assert html.index("allergen-summary") > html.index('class="scorebox"')
    assert html.index("allergen-summary") < html.index('<section id="ingredients">')
    assert 'href="#allergens"' in re.search(r'<p class="allergen-summary">.*?</p>', html, re.S).group(0)
    assert not re.search(r"\bsafe\b", summary, re.I)


def test_allergen_summary_flags_unchecked_ingredients(session, make_client):
    deps = make_deps(FakeLLM({}, unavailable=True), FakeBudget(allow=False))
    html = TestClient(create_app(deps_override=deps, limiter=RateLimiter(100))).get(f"/p/{BREAD}").text
    assert "some ingredients not yet checked" in allergen_summary(html)


def render_summary(groups):
    from jinja2 import Environment, FileSystemLoader

    from ingredientsbuddy.web.app import HERE

    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=True)
    return env.get_template("_allergen_summary.html").render(groups=groups)


def test_allergen_summary_contains_and_may_contain():
    a = lambda label: SimpleNamespace(label=label, because=[])  # noqa: E731
    html = render_summary({"contains": [a("Wheat"), a("Soybeans")], "may": [a("Fish")], "not_found": [], "unchecked": []})
    assert allergen_summary(html) == "Contains: wheat, soybeans · May contain: fish See allergen details ↓"


def test_allergen_summary_when_nothing_found_still_shows_and_never_says_safe():
    html = render_summary({"contains": [], "may": [], "not_found": [], "unchecked": []})
    assert allergen_summary(html) == "No common allergens found in listed ingredients See allergen details ↓"
    html = render_summary({"contains": [], "may": [], "not_found": [], "unchecked": ["spices"]})
    assert "found in the ingredients we could check" in allergen_summary(html)


def test_home_shows_a_looking_up_panel_while_the_lookup_runs(client):
    """Typed or scanned, the shopper sees a 'Looking up' panel and can't send the barcode twice."""
    home = client.get("/").text
    assert re.search(r'id="looking-up"[^>]*hidden', home) and 'role="status"' in home
    assert "Open Food Facts" in home and "USDA" in home
    js = client.get("/static/scan.js").text
    assert 'addEventListener("submit"' in js and "lookingUp(" in js
    assert re.search(r"lookingUp\(code\);\s*window\.location\.assign", js)  # camera path too
    assert ".disabled = true" in js and "preventDefault" in js  # a second click does nothing
    assert 'addEventListener("pageshow"' in js  # back button brings the form back


def test_scanner_asks_for_sharp_video_and_holds_portrait_full_screen(client):
    """Full-HD video with continuous focus; full screen locked to portrait where the phone allows it,
    and leaving full screen (back gesture) closes the camera."""
    js = client.get("/static/scan.js").text
    assert "width: { ideal: 1920 }" in js and "height: { ideal: 1080 }" in js
    assert 'focusMode: "continuous"' in js
    assert "requestFullscreen" in js and 'orientation.lock("portrait")' in js
    assert "exitFullscreen" in js and "orientation.unlock" in js
    assert 'addEventListener("fullscreenchange"' in js
    # full screen must be asked for first, while the tap still counts as the user's own action
    assert js.index("requestFullscreen") < js.index("getUserMedia({")
    css = client.get("/static/app.css").text
    assert "#scanner:fullscreen" in css


def _scanned_at(session, barcode):
    session.expire_all()
    return session.get(Product, barcode).last_scanned_at


def test_viewing_a_product_page_does_not_move_it_up_recent(session, client):
    client.get(f"/p/{BREAD}")
    first = _scanned_at(session, BREAD)
    assert first is not None  # the first fetch counts as a scan
    client.get(f"/p/{BREAD}")  # a link from Recent scans, a crawler, a bookmark
    assert _scanned_at(session, BREAD) == first


def test_scan_form_moves_a_known_product_up_recent(session, client):
    client.get(f"/p/{BREAD}")
    first = _scanned_at(session, BREAD)
    r = client.get(f"/scan?code={BREAD}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/p/{BREAD}"
    assert _scanned_at(session, BREAD) > first


def test_scan_form_with_an_unknown_or_bad_code_still_redirects(session, client):
    r = client.get("/scan?code=0000000000000", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/0000000000000"
    r = client.get("/scan?code=not-a-barcode", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/not-a-barcode"
    assert session.scalars(select(Product)).all() == []


def test_camera_scan_goes_through_the_scan_route(client):
    js = client.get("/static/scan.js").text
    assert '"/scan?code="' in js and 'assign("/p/"' not in js
