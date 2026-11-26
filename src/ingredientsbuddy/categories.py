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
# Values above these (per 100 g) are data-entry errors: no food has more than 100 g of a
# nutrient in 100 g, or more than 900 kcal (pure fat).
MAX_GRAMS_PER_100G = 100.0
MAX_KCAL_PER_100G = 900.0
# DuckDB inside the 768 MB app container: cap its memory and let it spill to disk.
DUCKDB_MEMORY_LIMIT = "512MB"


def plausible(key: str, value: float) -> bool:
    return value <= (MAX_KCAL_PER_100G if key == "energy-kcal" else MAX_GRAMS_PER_100G)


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


def duckdb_connect(temp_dir: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB capped at DUCKDB_MEMORY_LIMIT that spills to `temp_dir` (created)."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        config={
            "memory_limit": DUCKDB_MEMORY_LIMIT,
            "temp_directory": str(temp_dir),
            "preserve_insertion_order": False,
        }
    )


def is_url(source: str | Path) -> bool:
    return str(source).startswith("https://")


def load_httpfs(con: duckdb.DuckDBPyConnection) -> None:
    """Let `read_parquet` read https:// URLs (DuckDB range-reads only the columns a query needs)."""
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")


def build_category_averages(
    parquet: Path | str, out_csv: Path, min_products: int, temp_dir: Path | None = None
) -> int:
    """Write per-category mean/median/count nutrition (US products only); return the row count.

    Streams the Parquet in two aggregate queries (nothing is materialised as a table), with
    DuckDB capped at 512 MB and spilling to `temp_dir` (default: next to the output CSV).
    Implausible values (over 100 g, or 900 kcal, per 100 g) are left out.
    """
    names = [n for n, _, _ in NUTRIENTS]
    us = f"""
        SELECT list_distinct({COL_CATEGORIES}) AS cats, {COL_NUTRIMENTS} AS nutr
        FROM read_parquet(?) WHERE list_contains({COL_COUNTRIES}, ?)
    """
    con = duckdb_connect(temp_dir or out_csv.parent / ".duckdb-tmp")
    try:
        if is_url(parquet):
            load_httpfs(con)
        counts = con.execute(
            f"""
            SELECT tag, count(*) FROM (SELECT unnest(cats) AS tag FROM ({us}))
            GROUP BY tag HAVING count(*) >= ? ORDER BY tag
            """,
            [str(parquet), US_TAG, min_products],
        ).fetchall()
        stat_rows = con.execute(
            f"""
            SELECT tag, name, avg(v), median(v), count(v) FROM (
                SELECT unnest(cats) AS tag, n.{FIELD_NAME} AS name, n."{FIELD_100G}" AS v
                FROM (SELECT cats, unnest(nutr) AS n FROM ({us}))
                WHERE list_contains(?::VARCHAR[], n.{FIELD_NAME})
                  AND n."{FIELD_100G}" IS NOT NULL
                  AND isfinite(n."{FIELD_100G}") AND n."{FIELD_100G}" >= 0
                  AND n."{FIELD_100G}" <= CASE WHEN n.{FIELD_NAME} = 'energy-kcal' THEN ? ELSE ? END
            )
            GROUP BY tag, name
            """,
            [str(parquet), US_TAG, names, MAX_KCAL_PER_100G, MAX_GRAMS_PER_100G],
        ).fetchall()
    finally:
        con.close()

    stats: dict[str, dict[str, dict[str, float]]] = {}
    for tag, name, mean, median, n in stat_rows:
        stats.setdefault(tag, {})[name] = {"mean": mean, "median": median, "n": n}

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
    value: float | None  # None: the category has this nutrient but the product has no value
    median: float
    diff: float | None
    verdict: Literal["above", "below", "about", "missing"]


def compare_nutrition(
    nutriments: dict[str, Any],
    serving_quantity: float | Decimal | None,
    avg: CategoryAverage,
    min_products: int,
) -> list[NutrientComparison]:
    """Compare each nutrient per 100 g with the category median.

    A nutrient counts only when at least `min_products` category products have it. When the
    category has it and the product doesn't (or its value is implausible) it is listed as
    "missing". With no real comparison at all the result is empty.
    """
    serving = float(serving_quantity) if serving_quantity is not None else None
    result: list[NutrientComparison] = []
    for key, label, unit in NUTRIENTS:
        stat = avg.stats.get(key) or {}
        median, n = stat.get("median"), stat.get("n")
        if median is None or n is None or n < min_products:
            continue
        if not math.isfinite(median) or median == 0:
            continue
        scale = _GRAMS_TO_MG if unit == "mg" else 1
        value = per_100g(nutriments, key, serving)
        if value is None or not plausible(key, value):
            result.append(NutrientComparison(key, label, unit, None, median * scale, None, "missing"))
            continue
        value, typical = value * scale, median * scale
        diff = value - typical
        if abs(diff) <= ABOUT_FRACTION * typical:
            verdict: Literal["above", "below", "about", "missing"] = "about"
        else:
            verdict = "above" if diff > 0 else "below"
        result.append(NutrientComparison(key, label, unit, value, typical, diff, verdict))
    if all(c.verdict == "missing" for c in result):
        return []
    return result
