import csv
import json
from pathlib import Path

import duckdb
import pytest

from ingredientsbuddy.categories import (
    NutrientComparison,
    build_category_averages,
    compare_nutrition,
    load_category_averages,
    pick_category,
    per_100g,
)
from ingredientsbuddy.models import CategoryAverage


def _make_parquet(path: Path, rows: list[dict]) -> None:
    """Write rows in the shape of the real OFF food.parquet (list columns, nutriments structs)."""
    con = duckdb.connect()
    con.execute(
        'CREATE TABLE food (code VARCHAR, countries_tags VARCHAR[], categories_tags VARCHAR[], '
        'nutriments STRUCT(name VARCHAR, "100g" DOUBLE, serving DOUBLE)[])'
    )
    for r in rows:
        con.execute(
            "INSERT INTO food VALUES (?, ?, ?, ?)",
            [r["code"], r["countries"], r["categories"], r["nutriments"]],
        )
    con.execute(f"COPY food TO '{path.as_posix()}' (FORMAT parquet)")
    con.close()


def _nut(**kw: float) -> list[dict]:
    return [{"name": k.replace("_", "-"), "100g": v, "serving": None} for k, v in kw.items()]


def _cereal(i: int, country: str, sugars: float) -> dict:
    return {
        "code": f"{country}{i}",
        "countries": [f"en:{country}"],
        "categories": ["en:plant-based-foods", "en:breakfast-cereals"],
        "nutriments": _nut(sugars=sugars, sodium=0.4, energy_kcal=380),
    }


AVG = CategoryAverage(
    category_tag="en:x",
    label="X",
    product_count=50,
    stats={
        "sugars": {"mean": 12.0, "median": 10.0, "n": 40},
        "sodium": {"mean": 0.5, "median": 0.4, "n": 40},
    },
)
MIN_N = 30


def test_build_filters_us_and_min_products(tmp_path):
    rows = [_cereal(i, "united-states", float(i % 5 + 8)) for i in range(31)]
    rows += [_cereal(i, "france", 50.0) for i in range(40)]
    rows.append(
        {  # US snack with too few products to qualify; non-finite/negative values are ignored
            "code": "snack",
            "countries": ["en:united-states"],
            "categories": ["en:snacks"],
            "nutriments": _nut(sugars=-1.0),
        }
    )
    pq = tmp_path / "off.parquet"
    _make_parquet(pq, rows)
    out = tmp_path / "out.csv"

    assert build_category_averages(pq, out, min_products=30) == 2

    with out.open(newline="") as f:
        got = {r["category_tag"]: r for r in csv.DictReader(f)}
    assert set(got) == {"en:plant-based-foods", "en:breakfast-cereals"}
    cereal = got["en:breakfast-cereals"]
    assert cereal["label"] == "Breakfast cereals"
    assert int(cereal["product_count"]) == 31
    stats = json.loads(cereal["stats_json"])
    assert stats["sugars"]["mean"] == pytest.approx(sum(i % 5 + 8 for i in range(31)) / 31)
    assert stats["sodium"]["median"] == pytest.approx(0.4)
    assert stats["sugars"]["n"] == 31 and stats["energy-kcal"]["n"] == 31
    assert "fiber" not in stats


def test_build_drops_implausible_values_and_limits_duckdb_memory(tmp_path):
    rows = [_cereal(i, "united-states", 10.0) for i in range(30)]
    rows.append({"code": "bad", "countries": ["en:united-states"], "categories": ["en:breakfast-cereals"],
                 "nutriments": _nut(sugars=150.0, energy_kcal=2000.0, sodium=0.4)})
    pq = tmp_path / "off.parquet"
    _make_parquet(pq, rows)
    out = tmp_path / "out.csv"
    build_category_averages(pq, out, min_products=30)
    with out.open(newline="") as f:
        cereal = next(r for r in csv.DictReader(f) if r["category_tag"] == "en:breakfast-cereals")
    stats = json.loads(cereal["stats_json"])
    assert stats["sugars"] == {"mean": 10.0, "median": 10.0, "n": 30}
    assert stats["energy-kcal"]["n"] == 30 and stats["sodium"]["n"] == 31


def test_duckdb_connection_is_memory_capped_and_spills_to_disk(tmp_path):
    from ingredientsbuddy.categories import duckdb_connect

    con = duckdb_connect(tmp_path / "spill")
    try:
        limit, temp = con.execute(
            "SELECT current_setting('memory_limit'), current_setting('temp_directory')"
        ).fetchone()
    finally:
        con.close()
    assert limit == "488.2 MiB"  # 512MB
    assert Path(temp) == tmp_path / "spill" and (tmp_path / "spill").is_dir()


def test_load_replaces_table(session, tmp_path):
    session.add(CategoryAverage(category_tag="en:old", label="Old", product_count=99, stats={}))
    session.commit()
    csv_path = tmp_path / "c.csv"
    csv_path.write_text(
        "category_tag,label,product_count,stats_json\n"
        'en:breads,Breads,40,"{""sugars"": {""mean"": 3.0, ""median"": 2.0}}"\n'
    )
    assert load_category_averages(session, csv_path) == 1
    rows = session.query(CategoryAverage).all()
    assert [r.category_tag for r in rows] == ["en:breads"]
    assert rows[0].stats["sugars"]["mean"] == 3.0


def test_pick_most_specific(session):
    for tag in ("en:breads", "en:sandwich-breads"):
        session.add(CategoryAverage(category_tag=tag, label=tag, product_count=40, stats={}))
    session.commit()
    cats = ["en:plant-based-foods", "en:breads", "en:sandwich-breads"]
    assert pick_category(session, cats).category_tag == "en:sandwich-breads"
    assert pick_category(session, ["en:plant-based-foods", "en:breads", "en:other"]).category_tag == "en:breads"
    assert pick_category(session, ["en:nothing"]) is None
    assert pick_category(session, []) is None


def test_compare_about_and_above_against_median():
    about = compare_nutrition({"sugars_100g": 10.5, "sodium_100g": 0.4}, None, AVG, MIN_N)
    assert [(c.key, c.verdict) for c in about] == [("sugars", "about"), ("sodium", "about")]
    above = compare_nutrition({"sugars_100g": 15}, None, AVG, MIN_N)[0]
    assert above == NutrientComparison("sugars", "Sugar", "g", 15, 10.0, 5, "above")
    below = compare_nutrition({"sugars_100g": 5}, None, AVG, MIN_N)[0]
    assert below.verdict == "below" and below.diff == -5


def test_category_nutrient_missing_from_product_is_reported():
    got = compare_nutrition({"sugars_100g": 15}, None, AVG, MIN_N)
    assert [(c.key, c.verdict, c.value) for c in got] == [("sugars", "above", 15), ("sodium", "missing", None)]


def test_nutrient_with_too_few_category_products_is_skipped():
    avg = CategoryAverage(category_tag="en:x", label="X", product_count=50, stats={
        "sugars": {"mean": 12.0, "median": 10.0, "n": 29}, "fat": {"mean": 3.0, "median": 3.0},
        "sodium": {"mean": 0.5, "median": 0.4, "n": 30},
    })
    got = compare_nutrition({"sugars_100g": 15, "fat_100g": 9, "sodium_100g": 0.4}, None, avg, MIN_N)
    assert [c.key for c in got] == ["sodium"]


def test_implausible_product_values_are_not_compared():
    assert compare_nutrition({"sugars_100g": 150, "sodium_100g": 0.4}, None, AVG, MIN_N)[0].verdict == "missing"
    kcal = CategoryAverage(category_tag="en:x", label="X", product_count=50,
                           stats={"energy-kcal": {"mean": 400.0, "median": 380.0, "n": 40}})
    assert compare_nutrition({"energy-kcal_100g": 1200}, None, kcal, MIN_N) == []


def test_sodium_displayed_in_mg():
    c = compare_nutrition({"sodium_100g": 0.6}, None, AVG, MIN_N)[1]
    assert (c.unit, c.value, c.median, c.verdict) == ("mg", pytest.approx(600), pytest.approx(400), "above")


def test_zero_or_missing_average_skipped():
    avg = CategoryAverage(
        category_tag="en:x", label="X", product_count=50, stats={"sugars": {"mean": 0, "median": 0, "n": 40}}
    )
    assert compare_nutrition({"sugars_100g": 5, "fat_100g": 3}, None, avg, MIN_N) == []


def test_per_serving_conversion():
    assert per_100g({"sugars_serving": 6}, "sugars", 30) == 20


def test_per_100g_rejects_bad_values():
    assert per_100g({"sugars_100g": float("nan")}, "sugars", None) is None
    assert per_100g({"sugars_100g": float("inf")}, "sugars", None) is None
    assert per_100g({"sugars_100g": -2}, "sugars", None) is None
    assert per_100g({"sugars_serving": 6}, "sugars", 0) is None
    assert per_100g({"sugars_serving": 6}, "sugars", None) is None
    assert per_100g({"sugars_100g": 0}, "sugars", None) == 0


def test_no_nutrition_gives_empty_list():
    assert compare_nutrition({}, None, AVG, MIN_N) == []
