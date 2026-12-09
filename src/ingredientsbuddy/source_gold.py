"""Gold set for the ingredient source web check: draft candidates from our own products, grade the
check's outcomes against the owner's answers, and bound what an evaluation run can cost.

A gold record is one product (JSON lines, `benchmark/gold-sources/`):
    {"barcode", "name", "brand", "ingredients_text", "kind": "label" | "open",
     "ingredients": [{"ingredient_id", "ingredient", "label_name", "source_materials", "label_states",
                      "expected"}]}
`expected` is the owner's answer: the source materials a maker or label states (["corn"]), or []
when nobody states it. A drafted candidate has `expected: null` until the owner fills it.

Nothing here calls a model: `run_gold` is given the check to run (the CLI passes the real one).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy.allergen_check import MAX_ROUNDS, SEARCH_FEE_USD, STRUCTURE_MODEL, ProductFacts
from ingredientsbuddy.config import Settings
from ingredientsbuddy.models import Product
from ingredientsbuddy.scan import ScanResult
from ingredientsbuddy.source_check import OpenIngredient, SourceOutcome
from ingredientsbuddy.source_checks import open_ingredients, stored_result
from ingredientsbuddy.sourcing import stated_sources
from ingredientsbuddy.submissions import visible_clause

__all__ = ["check_gold", "draft_candidates", "gold_facts", "gold_scope", "grade", "load_gold", "run_gold", "worst_case_usd"]

# Worst-case token counts per call, for the cost bound only (real runs are usually far below):
# every search round reads up to this much (prompt plus search results) and writes its cap.
WORST_SEARCH_INPUT_TOKENS = 100_000
SEARCH_MAX_OUTPUT_TOKENS = 4_000  # allergen_check.create_search
WORST_STRUCTURE_INPUT_TOKENS = 20_000
STRUCTURE_MAX_OUTPUT_TOKENS = 2_000  # allergen_check.create_structured

Check = Callable[[ProductFacts, list[OpenIngredient]], SourceOutcome]


# -- drafting -----------------------------------------------------------------------------------


def _ingredients(result: ScanResult) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The result's label-stated eligible ingredients and its open ones, one entry per ingredient."""
    first, stated = {}, {}
    for item in result.items:
        first.setdefault(item.info.id, item)
        named = stated_sources(item.parsed, item.info)  # () unless the ingredient is eligible
        if named:
            stated.setdefault(item.info.id, set()).update(named)

    def entry(iid: int, states: list[str]) -> dict[str, Any]:
        item = first[iid]
        return {
            "ingredient_id": iid,
            "ingredient": item.info.canonical_name,
            "label_name": item.parsed.name,
            "source_materials": list(item.info.source_materials),
            "label_states": states,
            "expected": None,
        }

    label = [
        entry(iid, [m for m in first[iid].info.source_materials if m in stated[iid]]) for iid in first if iid in stated
    ]
    return label, [entry(x.ingredient_id, []) for x in open_ingredients(result)]


def _candidate(product: Product, kind: str, ingredients: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "barcode": product.barcode,
        "name": product.name,
        "brand": product.brand,
        "ingredients_text": product.ingredients_text,
        "kind": kind,
        "ingredients": ingredients,
    }


def draft_candidates(session: Session, n: int = 30) -> list[dict[str, Any]]:
    """About n products for the owner to answer: a third whose label states an eligible ingredient's
    source ("label", with those ingredients), the rest with eligible ingredients the label leaves
    open ("open", with those). When one kind runs short the other fills in. Only products the open
    data exports (a stored result, not an unreviewed shopper submission), most recently scanned
    first. Reads the database `session` is bound to; writes nothing."""
    labels: list[dict[str, Any]] = []
    opens: list[dict[str, Any]] = []
    products = session.scalars(
        select(Product)
        .where(Product.result.is_not(None), visible_clause())
        .order_by(Product.last_scanned_at.desc().nulls_last(), Product.barcode)
    )
    for product in products:
        if len(labels) >= n and len(opens) >= n:
            break
        result = stored_result(product)
        if result is None:
            continue
        stated, open_ = _ingredients(result)
        if stated:
            if len(labels) < n:
                labels.append(_candidate(product, "label", stated))
        elif open_ and len(opens) < n:
            opens.append(_candidate(product, "open", open_))
    k = min(len(labels), max(n // 3, n - len(opens)))
    return labels[:k] + opens[: n - k]


# -- the gold file ------------------------------------------------------------------------------


PRODUCT_KEYS = ("barcode", "ingredients")
INGREDIENT_KEYS = ("ingredient_id", "ingredient", "label_name", "source_materials", "expected")


def _problem(record: Any, seen: set[str]) -> str | None:
    """What is wrong with one gold record (`seen`: the barcodes before it), or None."""
    if not isinstance(record, dict):
        return "not a JSON object"
    missing = [k for k in PRODUCT_KEYS if k not in record]
    if missing:
        return f"missing {', '.join(missing)}"
    if not isinstance(record["barcode"], str) or not record["barcode"]:
        return "barcode must be a non-empty string"
    if record["barcode"] in seen:
        return "duplicate barcode (a second copy would be checked, and paid for, twice)"
    items = record["ingredients"]
    if not isinstance(items, list) or not items:
        return "ingredients must be a non-empty list"
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            return f"ingredient {n} is not a JSON object"
        name = item.get("ingredient") or f"ingredient {n}"
        missing = [k for k in INGREDIENT_KEYS if k not in item]
        if missing:
            return f"{name} is missing {', '.join(missing)}"
        if not isinstance(item["ingredient_id"], int) or isinstance(item["ingredient_id"], bool):
            return f"{name}: ingredient_id must be a number"
        materials = item["source_materials"]
        if not isinstance(materials, list) or not all(isinstance(m, str) for m in materials):
            return f"{name}: source_materials must be a list of strings"
        expected = item["expected"]
        if not isinstance(expected, list) or not all(isinstance(x, str) for x in expected):
            return (f'{name} has no expected answer; fill it with its stated sources (["corn"]) or [] when '
                    "nobody states it")
        if len(set(expected)) != len(expected):
            return f"{name}: expected names a source twice ({expected})"
        unknown = [x for x in expected if x not in materials]
        if unknown:
            return f"{name}: expected {unknown} is not among its source_materials {materials} (exact spelling)"
    return None


def check_gold(records: list[tuple[int, Any]], unit: str = "line") -> None:
    """Refuse a gold set before anything is spent: ValueError naming the first bad record (by `unit`
    number, and barcode when it has one) and its problem. Every product needs a barcode, seen once,
    and a non-empty list of ingredients; every ingredient needs INGREDIENT_KEYS, and its `expected`
    filled in with distinct values, each one of its `source_materials` (exact spelling). At least one
    product."""
    seen: set[str] = set()
    for n, record in records:
        problem = _problem(record, seen)
        if problem is not None:
            barcode = record.get("barcode") if isinstance(record, dict) else None
            where = f"gold {unit} {n}" + (f" (barcode {barcode})" if isinstance(barcode, str) and barcode else "")
            raise ValueError(f"{where}: {problem}")
        seen.add(record["barcode"])
    if not seen:
        raise ValueError("the gold set has no products")


def load_gold(path: Path) -> list[dict[str, Any]]:
    """The gold records of a JSON-lines file, checked whole (`check_gold`); ValueError naming the line
    and the problem otherwise."""
    numbered: list[tuple[int, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            numbered.append((n, json.loads(line)))
        except json.JSONDecodeError as e:
            raise ValueError(f"gold line {n}: not valid JSON ({e.msg})") from e
    check_gold(numbered)
    return [record for _, record in numbered]


def gold_facts(record: dict[str, Any]) -> ProductFacts:
    """What the check is told about the product: the record's own copy, so an eval needs no database.
    The page's allergen states only matter for flagging stored checks, so none are given."""
    return ProductFacts(record["barcode"], record.get("name"), record.get("brand"), record.get("ingredients_text"), {})


def gold_scope(record: dict[str, Any]) -> list[OpenIngredient]:
    return [
        OpenIngredient(x["ingredient_id"], x["label_name"], tuple(x["source_materials"])) for x in record["ingredients"]
    ]


# -- running and grading ------------------------------------------------------------------------


def worst_case_usd(settings: Settings, model: str, checks: int, max_searches: int | None = None) -> float:
    """An upper bound on what `checks` source checks cost with `model` as the search model: every
    search round paused and resumed (MAX_ROUNDS), each using all its searches (`max_searches`, by
    default the source check's cap) and reading WORST_SEARCH_INPUT_TOKENS, plus the structuring call.
    The origin check makes the same two calls and passes its own cap. KeyError for a model with no
    price."""
    searches = settings.source_check_max_searches if max_searches is None else max_searches
    search_in, search_out = settings.prices_per_mtok[model]
    struct_in, struct_out = settings.prices_per_mtok[STRUCTURE_MODEL]
    per_check = (
        MAX_ROUNDS * (WORST_SEARCH_INPUT_TOKENS * search_in + SEARCH_MAX_OUTPUT_TOKENS * search_out) / 1e6
        + MAX_ROUNDS * searches * SEARCH_FEE_USD
        + (WORST_STRUCTURE_INPUT_TOKENS * struct_in + STRUCTURE_MAX_OUTPUT_TOKENS * struct_out) / 1e6
    )
    return checks * per_check


def run_gold(
    gold: list[dict[str, Any]], check: Check
) -> tuple[dict[str, SourceOutcome], dict[str, tuple[str, float]]]:
    """Run `check` once per gold product. Returns the outcomes by barcode, and the failures by barcode
    as (error, dollars it spent before failing)."""
    outcomes: dict[str, SourceOutcome] = {}
    failed: dict[str, tuple[str, float]] = {}
    for record in gold:
        try:
            outcomes[record["barcode"]] = check(gold_facts(record), gold_scope(record))
        except Exception as exc:  # one failed product must not lose the paid results of the others
            failed[record["barcode"]] = (str(exc) or type(exc).__name__, float(getattr(exc, "cost_usd", 0.0) or 0.0))
    return outcomes, failed


def grade(gold: list[dict[str, Any]], outcomes: dict[str, SourceOutcome]) -> dict[str, Any]:
    """Score outcomes against the owner's answers, per distinct (ingredient, source material) claimed
    for a gold ingredient (several pages naming the same source count once):

    - correct: a claimed source that is in the ingredient's `expected`;
    - wrong_source: a claimed source not in a non-empty `expected` (the failure that matters most);
    - missed: an expected source the check did not claim;
    - false_found: a claimed source on an ingredient whose `expected` is [] (nobody states it).

    Claims for ingredients not in the record are ignored. Products with no outcome are listed in
    `not_run` and not scored. `cost_usd` sums the outcomes' cost; `cost_per_check` divides it by the
    checks scored. `wrong` and `false` list each such claim with its pages, for the owner to read."""
    check_gold(list(enumerate(gold, 1)), unit="record")
    report: dict[str, Any] = {
        "checks": 0, "ingredients": 0, "correct": 0, "wrong_source": 0, "missed": 0, "false_found": 0,
        "cost_usd": 0.0, "cost_per_check": 0.0, "not_run": [], "wrong": [], "false": [],
    }
    for record in gold:
        outcome = outcomes.get(record["barcode"])
        if outcome is None:
            report["not_run"].append(record["barcode"])
            continue
        report["checks"] += 1
        report["cost_usd"] += outcome.cost_usd
        pages: dict[tuple[int, str], list[str]] = {}
        for c in outcome.claims:
            urls = pages.setdefault((c.ingredient_id, c.source_material), [])
            if c.url not in urls:
                urls.append(c.url)
        for item in record["ingredients"]:
            report["ingredients"] += 1
            expected = item["expected"]
            claimed = [s for (iid, s) in pages if iid == item["ingredient_id"]]
            for source in claimed:
                if source in expected:
                    report["correct"] += 1
                    continue
                key = "wrong" if expected else "false"
                report["wrong_source" if expected else "false_found"] += 1
                report[key].append({
                    "barcode": record["barcode"], "ingredient": item["ingredient"], "source_material": source,
                    "expected": expected, "urls": pages[(item["ingredient_id"], source)],
                })
            report["missed"] += sum(1 for e in expected if e not in claimed)
    if report["checks"]:
        report["cost_per_check"] = report["cost_usd"] / report["checks"]
    return report
