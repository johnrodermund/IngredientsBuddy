import csv
import io
import json
import os
import stat
import zipfile
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from fakes import FakeBudget, FakeLLM
from test_scan import make_deps
from typer.testing import CliRunner

from ingredientsbuddy import opendata
from ingredientsbuddy.cli import app as cli_app
from ingredientsbuddy.models import (
    CategoryAverage,
    Ingredient,
    IngredientAlias,
    OriginCheck,
    Product,
    ProductIngredient,
    ProductIngredientSource,
    ProductOriginClaim,
    SourceCheck,
)
from ingredientsbuddy.opendata import ZIP_NAME, export_open_data
from ingredientsbuddy.web.app import create_app
from ingredientsbuddy.web.ratelimit import RateLimiter

FILES = {
    "ingredients.jsonl",
    "products.jsonl",
    "category_averages.csv",
    "rules.yaml",
    "nova_markers.yaml",
    "LICENSE.txt",
    "README.txt",
    "product_sources.jsonl",
    "product-origins.jsonl",
    "growing-regions.json",
}
FORBIDDEN = (
    "last_scanned_at", "times_seen", "created_at", "updated_at", "fetched_at", "data_checked_at",
    "2026-11-20", "2026-11-21",  # the product's scan and fetch dates
)


def make_client() -> TestClient:
    return TestClient(create_app(make_deps(FakeLLM(), FakeBudget()), RateLimiter(100)))


@pytest.fixture
def seeded(session):
    salt = Ingredient(
        canonical_name="salt",
        status="reviewed",
        step=2,
        default_role="functional",
        description="NaCl",
        reviewed_at=datetime(2026, 11, 1, tzinfo=UTC),
        times_seen=41,
    )
    maltodextrin = Ingredient(canonical_name="maltodextrin", status="ai", step=4, times_seen=7)
    session.add_all([salt, maltodextrin])
    session.flush()
    session.add_all(
        [
            IngredientAlias(ingredient_id=salt.id, name="sea salt"),
            IngredientAlias(ingredient_id=salt.id, name="salt"),
        ]
    )
    session.add(
        CategoryAverage(
            category_tag="en:breads",
            label="Breads",
            product_count=60,
            stats={"sugars": {"mean": 4.0, "median": 3.5}},
        )
    )
    session.add_all([
        Product(
            barcode="0012345678905",
            name="Open Bread",
            brand="Sunrise",
            off_categories=["en:breads"],
            ingredients_text="wheat flour, water",
            nutriments={"sugars_100g": 4.0},
            allergens_tags=["en:gluten"],
            nova_group=3,
            product_type="food",
            fetched_at=datetime(2026, 11, 21, tzinfo=UTC),
            last_scanned_at=datetime(2026, 11, 20, tzinfo=UTC),
            result={"score": {"score": 2}, "data_checked_at": "2026-11-21T00:00:00+00:00"},
            rules_version="r1",
        ),
        Product(barcode="0000000000017", name="No Result Yet", last_scanned_at=datetime(2026, 11, 20, tzinfo=UTC)),
    ])
    session.commit()
    return session


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n).decode("utf-8") for n in z.namelist()}


def test_export_writes_zip_with_all_files(seeded, tmp_path):
    path = export_open_data(seeded, tmp_path)
    assert path == tmp_path / ZIP_NAME
    files = read_zip(path)
    assert set(files) == FILES
    lines = files["ingredients.jsonl"].splitlines()
    assert len(lines) == 2
    rows = {json.loads(line)["canonical_name"]: json.loads(line) for line in lines}
    assert rows["salt"]["status"] == "reviewed"
    assert rows["maltodextrin"]["status"] == "ai"
    assert rows["salt"]["aliases"] == ["salt", "sea salt"]
    assert rows["salt"]["reviewed_at"].startswith("2026-11-01")
    assert rows["maltodextrin"]["reviewed_at"] is None
    assert "ODbL" in files["LICENSE.txt"] and "Open Food Facts" in files["LICENSE.txt"]
    assert "Exported: " in files["README.txt"]
    assert "version: " in files["rules.yaml"]
    only_tmp = {p.name for p in tmp_path.iterdir()}
    assert only_tmp == {ZIP_NAME}


def test_export_has_no_scan_history_or_activity(seeded, tmp_path):
    files = read_zip(export_open_data(seeded, tmp_path))
    for name, text in files.items():
        for word in FORBIDDEN:
            assert word not in text, f"{word} in {name}"
    for line in files["ingredients.jsonl"].splitlines():
        row = json.loads(line)
        timestamps = {k for k, v in row.items() if "_at" in k}
        assert timestamps == {"reviewed_at"}
        assert "times_seen" not in row


def test_category_csv_round_trips_stats(seeded, tmp_path):
    files = read_zip(export_open_data(seeded, tmp_path))
    rows = list(csv.DictReader(io.StringIO(files["category_averages.csv"])))
    assert rows == [
        {
            "category_tag": "en:breads",
            "label": "Breads",
            "product_count": "60",
            "stats_json": '{"sugars": {"mean": 4.0, "median": 3.5}}',
        }
    ]


def test_export_is_repeatable_and_replaces_zip(seeded, tmp_path):
    export_open_data(seeded, tmp_path)
    export_open_data(seeded, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [ZIP_NAME]


def test_live_route_uses_the_shared_serializer(seeded):
    client = make_client()
    live = client.get("/open-data/ingredients.json").json()["ingredients"]
    assert live == opendata.serialize_ingredients(seeded)
    cats = client.get("/open-data/category-averages.json").json()["categories"]
    assert cats == opendata.serialize_category_averages(seeded)


def test_open_data_page_without_export(session, tmp_path, monkeypatch):
    monkeypatch.setattr(opendata, "DEFAULT_OUT_DIR", tmp_path)
    html = make_client().get("/open-data").text
    assert "not exported yet" in html
    assert ZIP_NAME + '"' not in html and "/static/open-data/" not in html


def test_open_data_page_with_export_links_zip_first(seeded, tmp_path, monkeypatch):
    monkeypatch.setattr(opendata, "DEFAULT_OUT_DIR", tmp_path)
    export_open_data(seeded, tmp_path)
    html = make_client().get("/open-data").text
    assert "not exported yet" not in html
    link = f"/static/open-data/{ZIP_NAME}"
    assert link in html and f"Exported {datetime.now(UTC):%b} " in html
    assert html.index(link) < html.index("/open-data/ingredients.json")


def test_cli_export_with_out(seeded, tmp_path, monkeypatch):
    monkeypatch.setenv("IB_DATABASE_URL", seeded.get_bind().url.render_as_string(False))
    result = CliRunner().invoke(cli_app, ["export-open-data", "--out", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert set(read_zip(tmp_path / "o" / ZIP_NAME)) == FILES


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_zip_is_world_readable(seeded, tmp_path):
    path = export_open_data(seeded, tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_failed_export_keeps_previous_zip_and_leaves_no_tmp(seeded, tmp_path, monkeypatch):
    path = export_open_data(seeded, tmp_path)
    before = path.read_bytes()

    def boom(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "writestr", boom)
    with pytest.raises(OSError, match="disk full"):
        export_open_data(seeded, tmp_path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [ZIP_NAME]


def test_products_jsonl_has_off_fields_and_our_result(seeded, tmp_path):
    files = read_zip(export_open_data(seeded, tmp_path))
    rows = [json.loads(line) for line in files["products.jsonl"].splitlines()]
    assert [r["barcode"] for r in rows] == ["0012345678905"]  # products with a result only
    (row,) = rows
    assert row == {
        "barcode": "0012345678905",
        "name": "Open Bread",
        "brand": "Sunrise",
        "off_categories": ["en:breads"],
        "ingredients_text": "wheat flour, water",
        "nutriments": {"sugars_100g": 4.0},
        "serving_quantity": None,
        "allergens_tags": ["en:gluten"],
        "traces_tags": [],
        "nova_group": 3,
        "product_type": "food",
        "image_url": None,
        "origins": [],
        "manufacturing_places": [],
        "source": "off",
        "result": {"score": {"score": 2}},
        "rules_version": "r1",
    }
    assert "products.jsonl" in files["README.txt"] and "products.jsonl" in files["LICENSE.txt"]
    assert "No product" not in files["README.txt"]
    assert "USDA FoodData Central" in files["README.txt"]
    assert "USDA FoodData Central" in files["LICENSE.txt"]


def test_export_includes_short_label_and_product_image(seeded, tmp_path):
    salt = seeded.query(Ingredient).filter_by(canonical_name="salt").one()
    salt.short_label = "seasoning"
    seeded.get(Product, "0012345678905").image_url = "https://images.openfoodfacts.org/f.jpg"
    seeded.commit()
    files = read_zip(export_open_data(seeded, tmp_path))
    rows = {json.loads(line)["canonical_name"]: json.loads(line) for line in files["ingredients.jsonl"].splitlines()}
    assert rows["salt"]["short_label"] == "seasoning" and rows["maltodextrin"]["short_label"] is None
    (product,) = [json.loads(line) for line in files["products.jsonl"].splitlines()]
    assert product["image_url"] == "https://images.openfoodfacts.org/f.jpg"
    assert "short_label" in files["README.txt"] and "image_url" in files["README.txt"]


def test_export_includes_possible_allergens_and_primary_function(seeded, tmp_path):
    malto = seeded.query(Ingredient).filter_by(canonical_name="maltodextrin").one()
    malto.allergens_possible = ["corn", "wheat", "gluten"]
    malto.primary_function = "thickener_stabilizer"
    seeded.commit()
    files = read_zip(export_open_data(seeded, tmp_path))
    rows = {json.loads(line)["canonical_name"]: json.loads(line) for line in files["ingredients.jsonl"].splitlines()}
    assert rows["maltodextrin"]["allergens_possible"] == ["corn", "wheat", "gluten"]
    assert rows["maltodextrin"]["primary_function"] == "thickener_stabilizer"
    assert rows["salt"]["allergens_possible"] == [] and rows["salt"]["primary_function"] is None
    readme = files["README.txt"]
    assert "allergens_possible" in readme and "primary_function" in readme


def test_export_never_publishes_the_review_fields(seeded, tmp_path):
    malto = seeded.query(Ingredient).filter_by(canonical_name="maltodextrin").one()
    malto.needs_review, malto.review_note = True, "step: luna 3 / haiku 4"
    seeded.commit()
    files = read_zip(export_open_data(seeded, tmp_path))
    assert "needs_review" not in files["ingredients.jsonl"] and "review_note" not in files["ingredients.jsonl"]
    assert "luna 3" not in files["ingredients.jsonl"]
    assert all("needs_review" not in row and "review_note" not in row for row in opendata.serialize_ingredients(seeded))
    assert "review" not in files["README.txt"].lower().replace("reviewed", "")


# -- product_sources.jsonl -----------------------------------------------------------------------

BREAD = "0012345678905"
T0 = datetime(2026, 12, 1, tzinfo=UTC)


SOURCES = ["corn", "wheat", "potato", "tapioca", "cane", "beet"]


def _ingredient(session, name) -> Ingredient:
    """An ingredient whose source is unclear among SOURCES (eligible for web claims)."""
    found = session.query(Ingredient).filter_by(canonical_name=name).one_or_none()
    if found is None:
        found = Ingredient(canonical_name=name, status="ai")
        session.add(found)
    found.source_unclear, found.source_materials = True, list(SOURCES)
    session.flush()
    return found


def _label(session, barcode, ing, source, matched=True) -> None:
    session.add(ProductIngredientSource(
        barcode=barcode, ingredient_id=ing.id, label_name=ing.canonical_name, source_material=source,
        matched=matched, evidence="label", quote=source,
    ))


def _check(session, barcode, covered, day, status="done") -> SourceCheck:
    check = SourceCheck(
        barcode=barcode, scope=None, covered=[i.id for i in covered], status=status, client_hash="h",
        created_at=T0.replace(day=day), finished_at=T0.replace(day=day),
    )
    session.add(check)
    session.flush()
    return check


def _web(session, check, ing, source, status="reviewed") -> str:
    url = f"https://maker.example/{check.id}/{ing.canonical_name}/{source}/{status}"
    session.add(ProductIngredientSource(
        barcode=check.barcode, ingredient_id=ing.id, label_name=ing.canonical_name, source_material=source,
        evidence="web", quote=f"made from {source}", url=url, title="Maker", status=status, check_id=check.id,
    ))
    return url


def _uses(session, barcode, *ingredients) -> None:
    session.add_all(ProductIngredient(barcode=barcode, ingredient_id=i.id) for i in ingredients)


def _sources(path) -> list[dict]:
    return [json.loads(line) for line in read_zip(path)["product_sources.jsonl"].splitlines()]


def test_product_sources_label_claims_matched_once_each_and_url_null(seeded, tmp_path):
    malto, sugar = _ingredient(seeded, "maltodextrin"), _ingredient(seeded, "sugar")
    _uses(seeded, BREAD, malto, sugar)
    _label(seeded, BREAD, malto, "corn")
    _label(seeded, BREAD, malto, "corn")  # the ingredient listed twice with the same note
    _label(seeded, BREAD, sugar, "rice", matched=False)  # a source the knowledge base doesn't list
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert rows == [
        {"barcode": BREAD, "ingredient": "maltodextrin", "source_material": "corn", "evidence": "label", "url": None},
    ]


def test_product_sources_web_claims_reviewed_from_latest_covering_check_only(seeded, tmp_path):
    sugar, dextrose, starch = (_ingredient(seeded, n) for n in ("sugar", "dextrose", "modified starch"))
    _uses(seeded, BREAD, sugar, dextrose, starch)
    old = _check(seeded, BREAD, [sugar, dextrose], day=1)
    _web(seeded, old, sugar, "cane")  # reviewed, but a later check covered sugar: history
    dextrose_url = _web(seeded, old, dextrose, "corn")  # no later check covered dextrose: counts
    new = _check(seeded, BREAD, [sugar, starch], day=3)
    beet_url = _web(seeded, new, sugar, "beet")
    _web(seeded, new, sugar, "cane", status="unreviewed")
    _web(seeded, new, starch, "wheat", status="rejected")
    failed = _check(seeded, BREAD, [dextrose], day=5, status="failed")  # failed checks never count
    _web(seeded, failed, dextrose, "wheat")
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert rows == [
        {"barcode": BREAD, "ingredient": "dextrose", "source_material": "corn", "evidence": "web", "url": dextrose_url},
        {"barcode": BREAD, "ingredient": "sugar", "source_material": "beet", "evidence": "web", "url": beet_url},
    ]


def test_product_sources_web_source_on_two_pages_is_two_rows(seeded, tmp_path):
    sugar = _ingredient(seeded, "sugar")
    _uses(seeded, BREAD, sugar)
    check = _check(seeded, BREAD, [sugar], day=1)
    first = _web(seeded, check, sugar, "cane")
    seeded.add(ProductIngredientSource(
        barcode=BREAD, ingredient_id=sugar.id, label_name="sugar", source_material="cane", evidence="web",
        quote="cane sugar", url="https://shop.example/sugar", title="Shop", status="reviewed", check_id=check.id,
    ))
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert sorted(r["url"] for r in rows) == sorted([first, "https://shop.example/sugar"])
    assert {(r["ingredient"], r["source_material"], r["evidence"]) for r in rows} == {("sugar", "cane", "web")}


def test_product_sources_label_wins_over_web(seeded, tmp_path):
    malto = _ingredient(seeded, "maltodextrin")
    _uses(seeded, BREAD, malto)
    check = _check(seeded, BREAD, [malto], day=1)
    _web(seeded, check, malto, "wheat")  # reviewed before the label stated corn
    _label(seeded, BREAD, malto, "corn")
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert [(r["ingredient"], r["source_material"], r["evidence"]) for r in rows] == [("maltodextrin", "corn", "label")]


def test_product_sources_unmatched_label_row_does_not_hide_web(seeded, tmp_path):
    sugar = _ingredient(seeded, "sugar")
    _uses(seeded, BREAD, sugar)
    _label(seeded, BREAD, sugar, "rice", matched=False)
    check = _check(seeded, BREAD, [sugar], day=1)
    url = _web(seeded, check, sugar, "cane")
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert rows == [{"barcode": BREAD, "ingredient": "sugar", "source_material": "cane", "evidence": "web", "url": url}]


def test_product_sources_skip_ingredients_no_longer_on_the_product(seeded, tmp_path):
    malto, gone = _ingredient(seeded, "maltodextrin"), _ingredient(seeded, "glucose syrup")
    _uses(seeded, BREAD, malto)
    _label(seeded, BREAD, gone, "corn")  # claims outlived a re-read label
    check = _check(seeded, BREAD, [gone], day=1)
    _web(seeded, check, gone, "wheat")
    seeded.commit()
    assert _sources(export_open_data(seeded, tmp_path)) == []


def test_product_sources_only_for_exported_products(seeded, tmp_path):
    malto = _ingredient(seeded, "maltodextrin")
    seeded.add_all([
        Product(barcode="0000000000024", name="Shopper Snack", source="user", result={"score": {"score": 1}}),
        Product(barcode="0000000000031", name="Not Scored"),
    ])
    seeded.flush()
    for code in ("0000000000024", "0000000000031"):
        _uses(seeded, code, malto)
        _label(seeded, code, malto, "corn")
        _web(seeded, _check(seeded, code, [malto], day=1), malto, "wheat")
    seeded.commit()
    products = [json.loads(line)["barcode"] for line in read_zip(export_open_data(seeded, tmp_path))["products.jsonl"].splitlines()]
    assert products == [BREAD]
    assert _sources(export_open_data(seeded, tmp_path)) == []


def test_readme_describes_product_sources(seeded, tmp_path):
    readme = read_zip(export_open_data(seeded, tmp_path))["README.txt"]
    assert "product_sources.jsonl" in readme
    section = readme[readme.index("product_sources.jsonl fields"):]
    for field in ("barcode", "ingredient", "source_material", "evidence", "url"):
        assert field in section


def test_product_sources_web_claim_needs_a_source_still_listed(seeded, tmp_path):
    """F3: after the owner drops a source from the ingredient, a reviewed web claim naming it is not
    exported; one naming a source still listed is."""
    malto = _ingredient(seeded, "maltodextrin")
    _uses(seeded, BREAD, malto)
    check = _check(seeded, BREAD, [malto], day=1)
    _web(seeded, check, malto, "corn")
    wheat_url = _web(seeded, check, malto, "wheat")
    malto.source_materials = ["wheat", "potato", "tapioca"]
    seeded.commit()
    rows = _sources(export_open_data(seeded, tmp_path))
    assert rows == [{"barcode": BREAD, "ingredient": "maltodextrin", "source_material": "wheat", "evidence": "web",
                     "url": wheat_url}]


def test_product_sources_web_claims_all_outdated_export_nothing(seeded, tmp_path):
    """F3: every claim names a source no longer listed, or the ingredient is no longer eligible
    (source settled, or too few sources, or pending research): nothing exported for it."""
    malto, sugar, starch, dextrose = (
        _ingredient(seeded, n) for n in ("maltodextrin", "sugar", "modified starch", "dextrose")
    )
    _uses(seeded, BREAD, malto, sugar, starch, dextrose)
    check = _check(seeded, BREAD, [malto, sugar, starch, dextrose], day=1)
    _web(seeded, check, malto, "corn")
    _web(seeded, check, sugar, "cane")
    _web(seeded, check, starch, "corn")
    _web(seeded, check, dextrose, "corn")
    malto.source_materials = ["wheat", "potato"]
    sugar.source_unclear = False
    starch.source_materials = ["corn"]
    dextrose.status = "pending_research"
    seeded.commit()
    assert _sources(export_open_data(seeded, tmp_path)) == []


# -- product-origins.jsonl, growing-regions.json, product place lists -----------------------------


def _origin_check(session, barcode, day, status="done") -> OriginCheck:
    check = OriginCheck(
        barcode=barcode, status=status, client_hash="h", created_at=T0.replace(day=day),
        finished_at=T0.replace(day=day),
    )
    session.add(check)
    session.flush()
    return check


def _origin(session, check, place, status="reviewed", ing=None, kind="made", place_key=None,
            quote="Made in Minnesota", url=None) -> str:
    url = url if url is not None else f"https://maker.example/{check.id}/{place}/{status}"
    session.add(ProductOriginClaim(
        barcode=check.barcode, ingredient_id=ing.id if ing else None, label_name=ing.canonical_name if ing else None,
        kind=kind, place_text=place, place_key=place_key, quote=quote, url=url, title="Maker", status=status,
        check_id=check.id,
    ))
    return url


def _origins(path) -> list[dict]:
    return [json.loads(line) for line in read_zip(path)["product-origins.jsonl"].splitlines()]


def test_origins_export_reviewed_only(seeded, tmp_path):
    check = _origin_check(seeded, BREAD, day=1)
    url = _origin(seeded, check, "Minnesota", place_key="us-mn")
    _origin(seeded, check, "Iowa", status="unreviewed", place_key="us-ia")
    _origin(seeded, check, "Ohio", status="rejected", place_key="us-oh")
    seeded.commit()
    assert _origins(export_open_data(seeded, tmp_path)) == [
        {"barcode": BREAD, "ingredient": None, "kind": "made", "place": "Minnesota", "place_key": "us-mn", "url": url},
    ]


def test_origins_export_ingredient_claims_and_order(seeded, tmp_path):
    malto = seeded.query(Ingredient).filter_by(canonical_name="maltodextrin").one()
    check = _origin_check(seeded, BREAD, day=1)
    grown = _origin(seeded, check, "Iowa", ing=malto, kind="grown", place_key="us-ia", quote="corn from Iowa")
    made = _origin(seeded, check, "Somewhere far", quote="baked in Somewhere far")  # did not resolve: key null
    seeded.commit()
    assert opendata.serialize_product_origins(seeded) == [
        {"barcode": BREAD, "ingredient": None, "kind": "made", "place": "Somewhere far", "place_key": None, "url": made},
        {"barcode": BREAD, "ingredient": "maltodextrin", "kind": "grown", "place": "Iowa", "place_key": "us-ia",
         "url": grown},
    ]


def test_origins_export_skips_claims_a_shopper_cannot_see(seeded, tmp_path):
    """A claim without a quote, or without an http(s) link, is no finding: the page drops it."""
    check = _origin_check(seeded, BREAD, day=1)
    _origin(seeded, check, "Iowa", quote="")
    _origin(seeded, check, "Ohio", url="ftp://maker.example/ohio")
    _origin(seeded, check, "Utah", url="http://[bad")
    seeded.commit()
    assert _origins(export_open_data(seeded, tmp_path)) == []


def test_origins_export_latest_check_only(seeded, tmp_path):
    old = _origin_check(seeded, BREAD, day=1)
    _origin(seeded, old, "Iowa")  # reviewed, but a later check finished: history
    new = _origin_check(seeded, BREAD, day=3)
    url = _origin(seeded, new, "Minnesota")
    failed = _origin_check(seeded, BREAD, day=5, status="failed")  # failed and running checks never count
    _origin(seeded, failed, "Ohio")
    running = _origin_check(seeded, BREAD, day=6, status="running")
    _origin(seeded, running, "Utah")
    seeded.commit()
    rows = _origins(export_open_data(seeded, tmp_path))
    assert [(r["place"], r["url"]) for r in rows] == [("Minnesota", url)]


def test_origins_export_skips_unexported_products(seeded, tmp_path):
    seeded.add(Product(barcode="0000000000024", name="Shopper Snack", source="user", result={"score": {"score": 1}}))
    seeded.flush()
    for code in ("0000000000024", "0000000000017"):  # an unreviewed shopper submission; no result
        _origin(seeded, _origin_check(seeded, code, day=1), "Iowa")
    seeded.commit()
    assert _origins(export_open_data(seeded, tmp_path)) == []


def test_growing_regions_export_shape(seeded, tmp_path):
    from ingredientsbuddy import growing

    rows = opendata.serialize_growing_regions()
    assert len(rows) == len(growing.entries())
    corn = next(r for r in rows if r["crop"] == "corn")
    assert set(corn) == {"crop", "names", "places", "note", "references"}
    assert corn["names"][0] == "corn" and "maize" in corn["names"]
    assert corn["places"][0] == {"key": "region:us-midwest", "name": "US Midwest"}
    assert all(set(p) == {"key", "name"} for r in rows for p in r["places"])
    assert all(set(ref) == {"title", "url"} and ref["url"].startswith("https://")
               for r in rows for ref in r["references"])
    exported = json.loads(read_zip(export_open_data(seeded, tmp_path))["growing-regions.json"])
    assert exported["regions"] == rows
    assert "not verified" in exported["note"]


def test_products_export_has_place_lists(seeded, tmp_path):
    seeded.add(Product(
        barcode="0000000000048", name="Placed", result={"score": {"score": 1}},
        origins=["en:united-states"], manufacturing_places=["Minneapolis, Minnesota"],
    ))
    seeded.commit()
    rows = {r["barcode"]: r for r in opendata.serialize_products(seeded)}
    assert (rows[BREAD]["origins"], rows[BREAD]["manufacturing_places"]) == ([], [])  # NULL columns
    assert rows["0000000000048"]["origins"] == ["en:united-states"]
    assert rows["0000000000048"]["manufacturing_places"] == ["Minneapolis, Minnesota"]


def test_zip_contains_new_files(seeded, tmp_path):
    files = read_zip(export_open_data(seeded, tmp_path))
    assert {"product-origins.jsonl", "growing-regions.json"} <= set(files)
    readme = files["README.txt"]
    for name in ("product-origins.jsonl", "growing-regions.json", "origins", "manufacturing_places"):
        assert name in readme
    section = readme[readme.index("product-origins.jsonl fields"):]
    for field in ("barcode", "ingredient", "kind", "place", "place_key", "url"):
        assert field in section
    assert "not verified" in readme[readme.index("growing-regions.json fields"):]


def test_open_data_page_mentions_origin_files(session):
    html = make_client().get("/open-data").text
    assert "product-origins.jsonl" in html and "growing-regions.json" in html


def test_readme_place_wording():
    readme = " ".join(opendata.readme("2026-12-08").split())
    products = readme[readme.index("products.jsonl fields"):readme.index("product_sources.jsonl fields")]
    assert "as received" not in products
    assert products.count("at most 10 entries of at most 120 characters each") == 1
    origins = readme[readme.index("product-origins.jsonl fields"):readme.index("growing-regions.json fields")]
    assert "The place as our web check recorded it" in origins
    assert "as the web page states it" not in origins


@pytest.mark.parametrize("draft", [True, False])
def test_growing_draft_note_follows_the_flag(seeded, tmp_path, monkeypatch, draft):
    from ingredientsbuddy import growing

    monkeypatch.setattr(growing, "DRAFT", draft)
    files = read_zip(export_open_data(seeded, tmp_path))
    note = json.loads(files["growing-regions.json"])["note"]
    readme = files["README.txt"]
    listed = " ".join(readme[readme.index("growing-regions.json      "):readme.index("category_averages.csv     ")].split())
    fields = " ".join(readme[readme.index("growing-regions.json fields"):readme.index("category_averages.csv columns")].split())
    page = make_client().get("/open-data").text
    assert "Says nothing about any one product" in note
    assert "says nothing about any one product" in listed and "never where any one product" in fields
    for text in (note, listed, fields, page):
        assert ("verified" in text) is draft, text
        assert ("draft" in text) is draft, text
    assert opendata.growing_regions_note() == note
