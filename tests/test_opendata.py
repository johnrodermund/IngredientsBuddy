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
    Product,
    ProductIngredient,
    ProductIngredientSource,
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
