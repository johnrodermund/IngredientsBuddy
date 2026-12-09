"""Gold set for the origin web check: draft candidates from our own products, grade the check's
outcomes against the owner's answers, and bound what an evaluation run can cost.

A gold record is one product (JSON lines, `benchmark/gold-origins/`):
    {"barcode", "name", "brand", "ingredients_text",
     "subjects": [{"ingredient_id", "label_name", "expected": [{"kind", "place_key"}] | [] | null}]}
Subject 0 (ingredient_id 0) is the product itself and comes first; the others are the ingredients the
check asks about (`origin_checks.scope_for`). `expected` is the owner's answer: the places a maker or
label states (kind "made" for where the product is made, "grown" for where an ingredient comes from;
`place_key` a gazetteer key), [] when nobody states it, null while the owner has not answered. An
answer may carry more keys (the owner's "url"); grading ignores them.

A claim is correct only when its place key is an answer's key for the same subject and kind. A claim
in an answer's country under another key (Texas for Minnesota, Minnesota for "us", "us" for
Minnesota) is counted apart, as "same country, different place": never correct, never a wrong place.

Nothing here calls a model: `run_gold` is given the check to run (the CLI passes the real one).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy import places
from ingredientsbuddy.allergen_check import ProductFacts
from ingredientsbuddy.config import Settings
from ingredientsbuddy.models import Product
from ingredientsbuddy.origin_check import KINDS, PRODUCT, OriginClaim, OriginOutcome, Subject
from ingredientsbuddy.origin_checks import scope_for
from ingredientsbuddy.source_checks import stored_result
from ingredientsbuddy.source_gold import gold_facts
from ingredientsbuddy.source_gold import worst_case_usd as _source_worst_case_usd
from ingredientsbuddy.submissions import visible_clause

__all__ = ["draft_candidates", "grade", "judge", "load_gold", "run_gold", "worst_case_usd"]

Check = Callable[[ProductFacts, list[Subject]], OriginOutcome]
COUNTS = ("correct", "wrong", "same_country", "found_on_none", "missed")
RECORD_KEYS = ("barcode", "name", "brand", "ingredients_text", "subjects")


# -- drafting -----------------------------------------------------------------------------------


def draft_candidates(session: Session, limit: int = 60) -> list[dict[str, Any]]:
    """Up to `limit` products for the owner to answer, each with every subject a check would ask about
    (`scope_for`: the product first) and `expected: null`. Only products the open data exports (a
    stored result, not an unreviewed shopper submission), most recently scanned first. Reads the
    database `session` is bound to; writes nothing."""
    rows: list[dict[str, Any]] = []
    products = session.scalars(
        select(Product)
        .where(Product.result.is_not(None), visible_clause())
        .order_by(Product.last_scanned_at.desc().nulls_last(), Product.barcode)
    )
    for product in products:
        if len(rows) >= limit:
            break
        result = stored_result(product)
        if result is None:
            continue
        rows.append({
            "barcode": product.barcode,
            "name": product.name,
            "brand": product.brand,
            "ingredients_text": product.ingredients_text,
            "subjects": [
                {"ingredient_id": s.ingredient_id, "label_name": s.label_name, "expected": None}
                for s in scope_for(result)
            ],
        })
    return rows


# -- the gold file ------------------------------------------------------------------------------


def _country(place_key: Any) -> str | None:
    place = places.get(place_key) if isinstance(place_key, str) and place_key else None
    return place.country if place is not None else None


def _subject_name(subject: dict[str, Any], n: int) -> str:
    if subject.get("ingredient_id") == PRODUCT:
        return "the product"
    label = subject.get("label_name")
    return label if isinstance(label, str) and label else f"subject {n}"


def _key(place_key: Any) -> str | None:
    """The place key when it names a gazetteer place, else None."""
    return place_key if isinstance(place_key, str) and places.get(place_key) is not None else None


def _expected_problem(name: str, is_product: bool, expected: list[Any]) -> str | None:
    seen: set[tuple[str, str]] = set()
    for answer in expected:
        if not isinstance(answer, dict):
            return f"{name}: each expected answer must be a JSON object with kind and place_key"
        kind, key = answer.get("kind"), answer.get("place_key")
        if kind not in KINDS:
            return f'{name}: expected kind must be "made" or "grown", not {kind!r}'
        if is_product and kind != "made":
            return 'the product only takes kind "made" (where it is made); put "grown" on an ingredient'
        if not isinstance(key, str) or places.get(key) is None:
            return f"{name}: expected place_key {key!r} is not a known place (see src/ingredientsbuddy/content/places.yaml)"
        if _country(key) is None:
            return f"{name}: expected place_key {key!r} names no single country; use a country or state key"
        if (kind, key) in seen:
            return f"{name}: expected names place_key {key!r} twice for {kind!r}"
        seen.add((kind, key))
    return None


def _problem(record: Any, seen: set[str]) -> str | None:
    """What is wrong with one gold record (`seen`: the barcodes before it), or None."""
    if not isinstance(record, dict):
        return "not a JSON object"
    missing = [k for k in RECORD_KEYS if k not in record]
    if missing:
        return f"missing {', '.join(missing)}"
    if not isinstance(record["barcode"], str) or not record["barcode"]:
        return "barcode must be a non-empty string"
    for k in ("name", "brand", "ingredients_text"):  # what the check is told about the product
        if record[k] is not None and not isinstance(record[k], str):
            return f"{k} must be a string or null"
    if record["barcode"] in seen:
        return "duplicate barcode (a second copy would be checked, and paid for, twice)"
    subjects = record["subjects"]
    if not isinstance(subjects, list) or not subjects:
        return "subjects must be a non-empty list"
    if not isinstance(subjects[0], dict) or subjects[0].get("ingredient_id") != PRODUCT:
        return "the first subject must be the product itself (ingredient_id 0)"
    ids: set[int] = set()
    for n, subject in enumerate(subjects, 1):
        if not isinstance(subject, dict):
            return f"subject {n} is not a JSON object"
        name = _subject_name(subject, n)
        missing = [k for k in ("ingredient_id", "label_name", "expected") if k not in subject]
        if missing:
            return f"{name} is missing {', '.join(missing)}"
        iid = subject["ingredient_id"]
        if not isinstance(iid, int) or isinstance(iid, bool):
            return f"{name}: ingredient_id must be a number"
        if iid in ids:
            return f"{name} is listed twice"
        ids.add(iid)
        if not isinstance(subject["label_name"], str):
            return f"{name}: label_name must be a string"
        expected = subject["expected"]
        if expected is None:
            continue
        if not isinstance(expected, list):
            return f"{name}: expected must be a list of answers, [] when nobody states it, or null"
        problem = _expected_problem(name, iid == PRODUCT, expected)
        if problem is not None:
            return problem
    return None


def _answered(record: dict[str, Any]) -> bool:
    return all(s["expected"] is not None for s in record["subjects"])


def load_gold(path: Path) -> list[dict[str, Any]]:
    """The answered gold records of a JSON-lines file. Every record is checked first (an unanswered
    one too): ValueError naming the line (and barcode) and the problem, for malformed JSON, a missing
    key, an unknown place_key and the like. Records with any `expected: null` are then skipped;
    ValueError when none is left."""
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"gold line {n}: not valid JSON ({e.msg})") from e
        problem = _problem(record, seen)
        if problem is not None:
            barcode = record.get("barcode") if isinstance(record, dict) else None
            where = f"gold line {n}" + (f" (barcode {barcode})" if isinstance(barcode, str) and barcode else "")
            raise ValueError(f"{where}: {problem}")
        seen.add(record["barcode"])
        records.append(record)
    answered = [r for r in records if _answered(r)]
    if not answered:
        raise ValueError("the gold set has no answered records (fill in every subject's expected first)")
    return answered


def _scope(record: dict[str, Any]) -> list[Subject]:
    return [Subject(s["ingredient_id"], s["label_name"]) for s in record["subjects"]]


# -- running and grading ------------------------------------------------------------------------


def worst_case_usd(settings: Settings, model: str, checks: int) -> float:
    """The source gold set's cost bound with the origin check's search cap (the same two calls)."""
    return _source_worst_case_usd(settings, model, checks, max_searches=settings.origin_check_max_searches)


def _place_name(place_key: str) -> str:
    place = places.get(place_key)
    return place.name if place is not None else place_key


def judge(record: dict[str, Any], outcome: OriginOutcome) -> list[dict[str, Any]]:
    """One row per distinct claim about a subject of the record, and per expected answer not claimed,
    each with its "verdict" (one of COUNTS):

    - correct: the claim's place key is an expected key for that subject and kind;
    - same_country: not that, but the claim's country is an expected key's country for that subject
      and kind (another state of it, a state of an expected country, or the country of an expected
      state). Never correct, and not a wrong place either: the owner reads these apart;
    - wrong: the subject's expected is not [] and the claim is neither (a claim with no gazetteer
      key is always wrong there);
    - found_on_none: a claim for a subject whose expected is [] (nobody states it);
    - missed: an expected key no claim has.

    Claims are distinct per subject, kind and place key (by place text when they have no key), so
    several pages naming the same place count once and two states both count. Claims about other
    subjects are ignored."""
    subjects = {s["ingredient_id"]: s for s in record["subjects"]}
    claims: dict[tuple[int, str, str], OriginClaim] = {}
    for c in outcome.claims:
        key = _key(c.place_key)
        ident = f"key:{key}" if key else f"text:{c.place_text.casefold()}"
        claims.setdefault((PRODUCT if c.ingredient_id is None else c.ingredient_id, c.kind, ident), c)
    rows: list[dict[str, Any]] = []
    matched: set[tuple[int, str, str]] = set()
    for (sid, kind, _), c in claims.items():
        subject = subjects.get(sid)
        if subject is None:
            continue
        expected = subject["expected"]
        key, country = _key(c.place_key), _country(_key(c.place_key))
        if not expected:
            verdict = "found_on_none"
        elif key is not None and (kind, key) in {(e["kind"], e["place_key"]) for e in expected}:
            verdict = "correct"
            matched.add((sid, kind, key))
        elif country is not None and (kind, country) in {(e["kind"], _country(e["place_key"])) for e in expected}:
            verdict = "same_country"
        else:
            verdict = "wrong"
        rows.append({
            "verdict": verdict, "barcode": record["barcode"], "subject": _label(subject), "kind": kind,
            "claimed": c.place_text, "place_key": c.place_key,
            "expected": [_place_name(e["place_key"]) for e in expected],
            "quote": c.quote, "url": c.url,
        })
    for subject in record["subjects"]:
        for e in subject["expected"]:
            if (subject["ingredient_id"], e["kind"], e["place_key"]) not in matched:
                rows.append({
                    "verdict": "missed", "barcode": record["barcode"], "subject": _label(subject),
                    "kind": e["kind"], "expected": _place_name(e["place_key"]),
                })
    return rows


def _label(subject: dict[str, Any]) -> str:
    return "product" if subject["ingredient_id"] == PRODUCT else subject["label_name"]


def grade(record: dict[str, Any], outcome: OriginOutcome) -> dict[str, int]:
    """The counts of `judge`'s verdicts for one record."""
    counts = dict.fromkeys(COUNTS, 0)
    for row in judge(record, outcome):
        counts[row["verdict"]] += 1
    return counts


def run_gold(records: list[dict[str, Any]], check: Check) -> dict[str, Any]:
    """Run `check` once per gold record and grade it. Returns the totals of the COUNTS; "checks"
    (graded runs); "failed" by barcode (one failed product must not lose the paid results of the
    others); "cost_usd" (including what failed runs spent) and "cost_per_check" over every run; and,
    for the owner to read, "wrong_claims", "same_country_claims", "found_on_none_claims",
    "correct_claims" and "missed_answers"."""
    report: dict[str, Any] = {
        **dict.fromkeys(COUNTS, 0), "checks": 0, "failed": {}, "cost_usd": 0.0, "cost_per_check": 0.0,
        **{f"{v}_claims": [] for v in COUNTS if v != "missed"}, "missed_answers": [],
    }
    lists = {**{v: f"{v}_claims" for v in COUNTS if v != "missed"}, "missed": "missed_answers"}
    for record in records:
        try:
            outcome = check(gold_facts(record), _scope(record))
        except Exception as exc:
            report["failed"][record["barcode"]] = str(exc) or type(exc).__name__
            report["cost_usd"] += float(getattr(exc, "cost_usd", 0.0) or 0.0)
            continue
        report["checks"] += 1
        report["cost_usd"] += outcome.cost_usd
        for row in judge(record, outcome):
            verdict = row.pop("verdict")
            report[verdict] += 1
            report[lists[verdict]].append(row)
    runs = report["checks"] + len(report["failed"])
    if runs:
        report["cost_per_check"] = report["cost_usd"] / runs
    return report
