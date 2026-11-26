"""Seed the shared ingredient knowledge base ahead of time: seed list, gold import, cost estimate, run.

`ib seed` researches every name with two models (research.DualResearchLLM); see Task 19.
"""

import csv
import json
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy.categories import duckdb_connect
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import LLMUnavailable
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.parsing import is_plausible_name, normalize_name
from ingredientsbuddy.references import is_code_built_ecfr

# Column names of the OFF food.parquet export (like categories.py, not checked against the real file).
COL_COUNTRIES = "countries_tags"
COL_INGREDIENTS = "ingredients_tags"
COL_ADDITIVES = "additives_tags"
US_TAG = "en:united-states"

SEED_COLUMNS = ["name", "kind", "count"]
# Rough cost of one seeded name, both models together (gold A/B: Luna and Haiku about $0.0003
# each), only for the pre-sample notice. seed-estimate measures the real figure.
APPROX_USD_PER_NAME = 0.0006
GOLD_PATH = Path("benchmark/gold/gold.jsonl")


def sample_notice(sample: int) -> str:
    approx = sample * APPROX_USD_PER_NAME
    return f"Researching {sample} names with both seeding models to measure cost (~${approx:.3f})..."


# -- seed list ---------------------------------------------------------------


def tag_to_name(tag: str) -> str:
    """'en:wheat-flour' -> 'wheat flour'."""
    return tag.split(":", 1)[-1].replace("-", " ").strip()


def load_additive_names(taxonomy_json: Path) -> dict[str, str]:
    """English names from an OFF additives taxonomy JSON ({"en:e330": {"name": {"en": "Citric acid"}}})."""
    data = json.loads(taxonomy_json.read_text("utf-8"))
    names = {}
    for tag, entry in data.items():
        en = (entry.get("name") or {}).get("en")
        if en:
            names[tag] = en
    return names


def build_seed_list(
    parquet: Path,
    out_csv: Path,
    top: int = 2000,
    additive_names: Mapping[str, str] | None = None,
) -> int:
    """Write the `top` most common US names in total (additives and ingredients); return the row count.

    Both kinds are merged and ranked by product count, descending, name as the tie-break. A name
    seen as both an additive and an ingredient is kept once, with the higher count ("additive"
    on a tie).

    `additive_names` maps additive tags to English names (see load_additive_names); an additive
    missing from it is written under its code, e.g. "e330".
    """
    additive_names = additive_names or {}
    us = f"""
        SELECT list_distinct({COL_INGREDIENTS}) AS ing, list_distinct({COL_ADDITIVES}) AS adds
        FROM read_parquet(?) WHERE list_contains({COL_COUNTRIES}, ?)
    """
    con = duckdb_connect(out_csv.parent / ".duckdb-tmp")
    try:
        additive_rows = con.execute(
            f"""
            SELECT tag, count(*) AS n FROM (SELECT unnest(adds) AS tag FROM ({us}))
            GROUP BY tag ORDER BY n DESC, tag
            """,
            [str(parquet), US_TAG],
        ).fetchall()
        ingredient_rows = con.execute(
            f"""
            SELECT tag, count(*) AS n FROM (SELECT unnest(ing) AS tag FROM ({us}))
            WHERE tag LIKE 'en:%'
            GROUP BY tag ORDER BY n DESC, tag
            """,
            [str(parquet), US_TAG],
        ).fetchall()
    finally:
        con.close()

    # One row per distinct name: the higher count wins, and "additive" wins a tie.
    best: dict[str, tuple[str, int]] = {}
    candidates = [
        (additive_names.get(tag, tag_to_name(tag)).strip().lower(), "additive", n) for tag, n in additive_rows
    ] + [(tag_to_name(tag), "ingredient", n) for tag, n in ingredient_rows]
    for name, kind, n in candidates:
        if not name:
            continue
        held = best.get(name)
        if held is None or n > held[1] or (n == held[1] and kind == "additive"):
            best[name] = (kind, n)
    # Most common first (name breaks ties), capped at `top` names in total across both kinds.
    ranked = sorted(best.items(), key=lambda item: (-item[1][1], item[0]))[:top]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SEED_COLUMNS)
        for name, (kind, n) in ranked:
            writer.writerow([name, kind, n])
    return len(ranked)


def load_seed_names(csv_path: Path) -> list[str]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        return [r["name"] for r in csv.DictReader(f)]


# -- direct research ----------------------------------------------------------


@dataclass
class SeedReport:
    researched: int = 0  # drafts stored
    pending: int = 0  # refused, invalid or failed: left as pending_research
    skipped_known: int = 0
    spent_usd: float = 0.0
    stopped: str | None = None  # "max_usd" | "llm_unavailable" | "error" | None


@dataclass
class Estimate:
    sampled: int
    mean_usd: float
    remaining: int
    projected_usd: float
    reliable: bool = True  # False when the sample stopped early: the projection must not be trusted


def is_known(session: Session, key: str) -> bool:
    return (
        session.scalar(select(IngredientAlias.id).where(IngredientAlias.name == key).limit(1)) is not None
        or session.scalar(select(Ingredient.id).where(Ingredient.canonical_name == key).limit(1)) is not None
    )


def run_direct(kb: KnowledgeBase, names: list[str], max_usd: float, concurrency: int = 4) -> SeedReport:
    """Research unknown names one call each and store them; stop once spend reaches `max_usd`.

    The LLM calls run in a thread pool. Everything that touches the database (known-name
    checks, store_draft, budget recording) stays on this thread: one session is not thread-safe.
    Spend is checked before each new submission, so up to `concurrency - 1` calls already in
    flight can push the total slightly past `max_usd`.
    """
    report = SeedReport()
    queue = deque(names)
    seen: set[str] = set()
    in_flight: dict[Future, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        while True:
            while queue and len(in_flight) < concurrency and report.stopped is None:
                if report.spent_usd >= max_usd:
                    report.stopped = "max_usd"
                    break
                name = queue.popleft()
                key = normalize_name(name)
                if not is_plausible_name(key):
                    continue
                if key in seen or is_known(kb.session, key):
                    report.skipped_known += 1
                    continue
                seen.add(key)
                in_flight[pool.submit(kb.llm.research, name)] = name
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                _finish_direct(kb, report, in_flight.pop(fut), fut)
    return report


def _finish_direct(kb: KnowledgeBase, report: SeedReport, name: str, fut: Future) -> None:
    try:
        draft, usage = fut.result()
    except LLMUnavailable:
        report.stopped = report.stopped or "llm_unavailable"
        return
    except Exception:
        # Stop submitting; the loop still drains the other in-flight (billed) calls.
        report.stopped = "error"
        return
    try:
        report.spent_usd += kb.budget.record(usage)
        if draft is None:
            kb.mark_pending(name)
            report.pending += 1
        else:
            kb.store_draft(draft, name)
            report.researched += 1
        kb.session.commit()
    except Exception:
        kb.session.rollback()
        raise


def estimate(kb: KnowledgeBase, names: list[str], sample: int = 25) -> Estimate:
    """Research `sample` unknown names (they are stored) and project the cost of the rest.

    The cost is whatever kb.llm spends, so with the seeding setup it covers both models.
    """
    unknown: dict[str, str] = {}
    for name in names:
        key = normalize_name(name)
        if is_plausible_name(key) and key not in unknown and not is_known(kb.session, key):
            unknown[key] = name
    todo = list(unknown.values())
    report = run_direct(kb, todo[:sample], max_usd=float("inf"), concurrency=1)
    sampled = report.researched + report.pending
    mean = report.spent_usd / sampled if sampled else 0.0
    remaining = len(todo) - sampled
    projected = mean * remaining
    reliable = report.stopped is None and sampled == min(sample, len(todo))
    return Estimate(sampled, mean, remaining, projected, reliable)


# -- gold import -----------------------------------------------------------------


def import_gold(kb: KnowledgeBase, path: Path = GOLD_PATH) -> int:
    """Store every gold record (benchmark/gold/gold.jsonl) whose name is not already known; return the count.

    Run before `ib seed`, so seeding skips these names. Gold drafts are v1, mapped as migration
    0004 maps v1 rows: the draft's allergens are definite, or possible when the source is unclear.
    primary_function is null and the role, step and source_unclear are the gold (owner) values.
    Rows are stored with status "ai" and needs_review false. Only code-built eCFR section links
    are kept as references, marked "unverified-structural" (no network here). Idempotent: a
    second run stores 0. Commits once at the end.
    """
    stored = 0
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip() and _import_gold_record(kb, json.loads(line)):
                    stored += 1
        kb.session.commit()
    except Exception:
        kb.session.rollback()
        raise
    return stored


def _import_gold_record(kb: KnowledgeBase, record: dict) -> bool:
    draft, gold = record["draft"], record["gold"]
    name = normalize_name(record["name"])
    canonical = normalize_name(draft["canonical_name"])
    if not is_plausible_name(canonical) or is_known(kb.session, name) or is_known(kb.session, canonical):
        return False
    unclear = bool(gold["source_unclear"])
    allergens = list(dict.fromkeys(draft.get("allergens") or []))
    ing = Ingredient(
        canonical_name=canonical,
        status="ai",
        short_label=draft.get("short_label") or None,
        step=int(gold["step"]),
        default_role=gold["role"],
        primary_function=None,
        step_reason=draft.get("step_reason"),
        description=draft.get("description"),
        source_materials=list(draft.get("source_materials") or []),
        allergens=[] if unclear else allergens,
        allergens_possible=allergens if unclear else [],
        source_unclear=unclear,
        references=[
            {"title": r["title"], "url": r["url"], "check": "unverified-structural"}
            for r in draft.get("references") or []
            if is_code_built_ecfr(r.get("url", ""))
        ],
        needs_review=False,
        review_note=None,
    )
    kb.session.add(ing)
    kb.session.flush()
    kb.add_aliases(ing, [canonical, name, *(draft.get("aliases") or [])])
    return True
