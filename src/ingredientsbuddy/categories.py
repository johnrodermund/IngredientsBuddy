"""US category nutrition averages (built from the Open Food Facts Parquet export) and comparison."""

import csv
import json
import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import duckdb
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ingredientsbuddy.models import CategoryAverage

# (OFF nutrient name, display label, display unit). Sodium is stored in grams by OFF.
NUTRIENTS: list[tuple[str, str, str]] = [
    ("energy-kcal", "Calories", "kcal"),
    ("sugars", "Sugar", "g"),
    ("added-sugars", "Added sugar", "g"),
    ("fat", "Fat", "g"),
    ("saturated-fat", "Saturated fat", "g"),
    ("sodium", "Sodium", "mg"),
    ("fiber", "Fiber", "g"),
    ("proteins", "Protein", "g"),
]

# Column and field names of the OFF food.parquet export.
# Verify against the real export before running (they were not checked against the real file).
COL_CODE = "code"
COL_COUNTRIES = "countries_tags"  # list of strings
COL_CATEGORIES = "categories_tags"  # list of strings
COL_NUTRIMENTS = "nutriments"  # list of structs
FIELD_NAME = "name"
FIELD_100G = "100g"

US_TAG = "en:united-states"
ABOUT_FRACTION = 0.10
_GRAMS_TO_MG = 1000


def per_100g(nutriments: dict[str, Any], key: str, serving_quantity: float | None) -> float | None:
    """Value per 100 g, or None if unknown, negative or non-finite."""
    value = nutriments.get(f"{key}_100g")
    if value is None:
        serving = nutriments.get(f"{key}_serving")
        if serving is None or not serving_quantity or float(serving_quantity) <= 0:
            return None
        try:
            value = float(serving) * 100 / float(serving_quantity)
        except (TypeError, ValueError):
            return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def category_label(tag: str) -> str:
    """'en:sandwich-breads' -> 'Sandwich breads'."""
    name = tag.split(":", 1)[-1].replace("-", " ").strip()
    return name[:1].upper() + name[1:]


def build_category_averages(parquet: Path, out_csv: Path, min_products: int) -> int:
    """Write per-category mean/median nutrition (US products only); return the row count."""
    names = [n for n, _, _ in NUTRIENTS]
    con = duckdb.connect()
    try:
        con.execute(
            f"""
            CREATE TEMP TABLE us AS
            SELECT {COL_CODE} AS code, {COL_CATEGORIES} AS cats, {COL_NUTRIMENTS} AS nutr
            FROM read_parquet(?)
            WHERE list_contains({COL_COUNTRIES}, ?)
            """,
            [str(parquet), US_TAG],
        )
        con.execute("CREATE TEMP TABLE cat AS SELECT DISTINCT code, unnest(cats) AS tag FROM us")
        con.execute(
            f"""
            CREATE TEMP TABLE nut AS
            SELECT code, n.{FIELD_NAME} AS name, n."{FIELD_100G}" AS v
            FROM (SELECT code, unnest(nutr) AS n FROM us)
            WHERE list_contains(?::VARCHAR[], n.{FIELD_NAME})
              AND n."{FIELD_100G}" IS NOT NULL
              AND isfinite(n."{FIELD_100G}") AND n."{FIELD_100G}" >= 0
            """,
            [names],
        )
        counts = con.execute(
            "SELECT tag, count(*) FROM cat GROUP BY tag HAVING count(*) >= ? ORDER BY tag",
            [min_products],
        ).fetchall()
        stat_rows = con.execute(
            """
            SELECT cat.tag, nut.name, avg(nut.v), median(nut.v)
            FROM cat JOIN nut USING (code)
            GROUP BY cat.tag, nut.name
            """
        ).fetchall()
    finally:
        con.close()

    stats: dict[str, dict[str, dict[str, float]]] = {}
    for tag, name, mean, median in stat_rows:
        stats.setdefault(tag, {})[name] = {"mean": mean, "median": median}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category_tag", "label", "product_count", "stats_json"])
        for tag, count in counts:
            writer.writerow(
                [tag, category_label(tag), count, json.dumps(stats.get(tag, {}), sort_keys=True)]
            )
    return len(counts)


def load_category_averages(session: Session, csv_path: Path) -> int:
    """Replace the category_average table with the CSV contents, in one transaction."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = [
            CategoryAverage(
                category_tag=r["category_tag"],
                label=r["label"],
                product_count=int(r["product_count"]),
                stats=json.loads(r["stats_json"]),
            )
            for r in csv.DictReader(f)
        ]
    try:
        session.execute(delete(CategoryAverage))
        session.add_all(rows)
        session.commit()
    except Exception:
        session.rollback()
        raise
    return len(rows)


def pick_category(session: Session, off_categories: list[str]) -> CategoryAverage | None:
    """The most specific category (last in the list) that has an average."""
    if not off_categories:
        return None
    found = {
        c.category_tag: c
        for c in session.scalars(
            select(CategoryAverage).where(CategoryAverage.category_tag.in_(off_categories))
        )
    }
    for tag in reversed(off_categories):
        if tag in found:
            return found[tag]
    return None


@dataclass
class NutrientComparison:
    key: str
    label: str
    unit: str
    value: float
    average: float
    diff: float
    verdict: Literal["above", "below", "about"]


def compare_nutrition(
    nutriments: dict[str, Any], serving_quantity: float | Decimal | None, avg: CategoryAverage
) -> list[NutrientComparison]:
    """Compare each known nutrient per 100 g with the category mean."""
    serving = float(serving_quantity) if serving_quantity is not None else None
    result: list[NutrientComparison] = []
    for key, label, unit in NUTRIENTS:
        value = per_100g(nutriments, key, serving)
        mean = (avg.stats.get(key) or {}).get("mean")
        if value is None or mean is None or not math.isfinite(mean) or mean == 0:
            continue
        if unit == "mg":
            value, mean = value * _GRAMS_TO_MG, mean * _GRAMS_TO_MG
        diff = value - mean
        if abs(diff) <= ABOUT_FRACTION * mean:
            verdict: Literal["above", "below", "about"] = "about"
        else:
            verdict = "above" if diff > 0 else "below"
        result.append(NutrientComparison(key, label, unit, value, mean, diff, verdict))
    return result
