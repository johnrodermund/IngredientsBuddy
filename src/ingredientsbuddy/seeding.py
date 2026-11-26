"""Seed the shared ingredient knowledge base ahead of time: seed list, gold import, cost estimate, run.

`ib seed` researches every name with two models (research.DualResearchLLM); see Task 19.
"""

import csv
import json
import re
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy.allergens import normalize_source
from ingredientsbuddy.categories import duckdb_connect, is_url, load_us_rows
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import ALLERGEN_KEYS, LLMUnavailable
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.parsing import is_plausible_name, normalize_name
from ingredientsbuddy.references import is_code_built_ecfr
from ingredientsbuddy.research import MAX_CONSECUTIVE_UNAVAILABLE, PRIMARY_NO_ANSWER, SECOND_NO_ANSWER

# Column names of the OFF food.parquet export (like categories.py, not checked against the real file).
COL_COUNTRIES = "countries_tags"
# The parsed ingredients as listed, without the taxonomy ancestors that ingredients_tags adds (R49).
COL_INGREDIENTS = "ingredients_original_tags"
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


E_NUMBER = re.compile(r"^e\d[\dx]{1,3}[a-z]*$")
E_PREFIX = re.compile(r"^e\d[\dx]{1,3}[a-z]*(?:\s*[-–—]\s*|\s+)(?=\S)")
# Label-parsing fragments that are not ingredient names (R50).
FRAGMENT_PHRASES = re.compile(r"\b(?:contains|less than|and less|one and more|the following|each of)\b")
FRAGMENT_EDGE_WORDS = frozenset({"and", "or", "with", "of"})
US_SPELLING = {
    "flavour": "flavor", "flavouring": "flavoring", "colour": "color", "colouring": "coloring",
    "soya": "soy", "fibre": "fiber", "yoghurt": "yogurt", "caramelised": "caramelized",
    "stabiliser": "stabilizer", "aluminium": "aluminum", "sulphite": "sulfite",
    "sulphate": "sulfate", "sulphur": "sulfur",
}  # fmt: skip


def normalize_seed_name(name: str) -> str:
    """Lower-case, drop a leading E-number prefix ("e330 - citric acid"), US spelling, whole words only."""
    name = E_PREFIX.sub("", " ".join(name.lower().split()).strip())
    return " ".join(US_SPELLING.get(word, word) for word in name.split())


def is_name_fragment(name: str) -> bool:
    """True for label-parsing debris: too few letters, "undefined", list phrases, a dangling joiner."""
    if E_NUMBER.match(name):
        return False  # a bare additive code kept because the taxonomy has no name for it
    words = name.split()
    return (
        sum(c.isalpha() and c.isascii() for c in name) < 3
        or name == "undefined"
        or FRAGMENT_PHRASES.search(name) is not None
        or words[0] in FRAGMENT_EDGE_WORDS
        or words[-1] in FRAGMENT_EDGE_WORDS
    )


def load_additive_names(taxonomy_json: Path | str, user_agent: str = "") -> dict[str, str]:
    """English names from an OFF additives taxonomy JSON ({"en:e330": {"name": {"en": "Citric acid"}}}).

    `taxonomy_json` is a local file or an https:// URL (fetched with a 30 s timeout).
    """
    if is_url(taxonomy_json):
        response = httpx.get(
            str(taxonomy_json), headers={"User-Agent": user_agent}, timeout=30, follow_redirects=True
        )
        response.raise_for_status()
        data = response.json()
    else:
        data = json.loads(Path(taxonomy_json).read_text("utf-8"))
    names = {}
    for tag, entry in data.items():
        en = (entry.get("name") or {}).get("en")
        if en:
            names[tag] = en
    return names


def build_seed_list(
    parquet: Path | str,
    out_csv: Path,
    top: int = 2000,
    additive_names: Mapping[str, str] | None = None,
    user_agent: str = "",
) -> int:
    """Write the `top` most common US names in total (additives and ingredients); return the row count.

    Both kinds are merged and ranked by product count, descending, name as the tie-break. A name
    seen as both an additive and an ingredient is kept once, with the higher count ("additive"
    on a tie).

    `additive_names` maps additive tags to English names (see load_additive_names); an additive
    missing from it is written under its code, e.g. "e330".
    """
    additive_names = additive_names or {}
    con = duckdb_connect(out_csv.parent / ".duckdb-tmp")
    try:
        table = load_us_rows(
            con,
            parquet,
            f"list_distinct({COL_INGREDIENTS}) AS ing, list_distinct({COL_ADDITIVES}) AS adds",
            user_agent,
        )
        us = f"SELECT ing, adds FROM {table}"
        additive_rows = con.execute(
            f"""
            SELECT tag, count(*) AS n FROM (SELECT unnest(adds) AS tag FROM ({us}))
            GROUP BY tag ORDER BY n DESC, tag
            """,
        ).fetchall()
        ingredient_rows = con.execute(
            f"""
            SELECT tag, count(*) AS n FROM (SELECT unnest(ing) AS tag FROM ({us}))
            WHERE tag LIKE 'en:%'
            GROUP BY tag ORDER BY n DESC, tag
            """,
        ).fetchall()
    finally:
        con.close()

    # One row per distinct name: the higher count wins, and "additive" wins a tie.
    best: dict[str, tuple[str, int]] = {}
    candidates = [
        (normalize_seed_name(additive_names.get(tag, tag_to_name(tag))), "additive", n)
        for tag, n in additive_rows
    ] + [
        (normalize_seed_name(name), "ingredient", n)
        for tag, n in ingredient_rows
        if not E_NUMBER.match(name := tag_to_name(tag))  # bare E-numbers: the additive rows cover them
    ]
    for name, kind, n in candidates:
        if not name or is_name_fragment(name):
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
    # "max_usd" | "llm_unavailable" | "error" | "<model> unavailable N times in a row" | None
    stopped: str | None = None
    # Dual research only: drafts stored from one model because the other gave no answer, by the
    # label of the model that did answer (e.g. {"luna": 3, "haiku": 0}).
    answered_alone: dict[str, int] = field(default_factory=dict)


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
    report = SeedReport(answered_alone=dict.fromkeys(_labels(kb.llm), 0))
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
                _check_model_down(kb.llm, report)
    return report


def _labels(llm: Any) -> tuple[str, ...]:
    """(primary label, second label) of a dual research client; () for a single model."""
    if hasattr(llm, "primary_label") and hasattr(llm, "second_label"):
        return llm.primary_label, llm.second_label
    return ()


def _check_model_down(llm: Any, report: SeedReport) -> None:
    """Stop the run once one dual-research model has been unavailable many calls in a row.

    A revoked key or an outage on one side would otherwise store every name single-model and
    put the whole seed list on the review list.
    """
    down_model = getattr(llm, "down_model", None)
    if report.stopped is None and callable(down_model):
        label = down_model(MAX_CONSECUTIVE_UNAVAILABLE)
        if label is not None:
            report.stopped = f"{label} unavailable {MAX_CONSECUTIVE_UNAVAILABLE} times in a row"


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
            _count_alone(kb.llm, report, getattr(draft, "review_note", None))
        kb.session.commit()
    except Exception:
        kb.session.rollback()
        raise


def _count_alone(llm: Any, report: SeedReport, note: str | None) -> None:
    labels = _labels(llm)
    if labels and note in (SECOND_NO_ANSWER, PRIMARY_NO_ANSWER):
        label = labels[0] if note == SECOND_NO_ANSWER else labels[1]
        report.answered_alone[label] = report.answered_alone.get(label, 0) + 1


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
    """Store every gold record (benchmark/gold/gold.jsonl) not already researched; return the count.

    Run before `ib seed`, so seeding skips these names. A name with no row is stored; a
    pending_research row is filled from gold in place (never researched later); an "ai" or
    "reviewed" row is left alone. Allergens (ruling R46):

    - definite: the v1 draft mapped as migration 0004 maps v1 rows (the draft's allergens are
      definite, or possible when the source is unclear);
    - possible: that mapping's possible list plus (gold required + gold optional) - definite,
      except for an undisclosed source (no required allergen, source unclear, no source
      materials: "natural flavors"), whose possible list stays as the v1 mapping gives it;
    - allergen words are normalized to the 11 keys ("soy" -> "soybeans").

    primary_function is null and the role, step and source_unclear are the gold (owner) values.
    Rows get status "ai" and needs_review false. Only code-built eCFR section links are kept as
    references, marked "unverified-structural" (no network here). Idempotent: a second run
    stores 0. Commits once at the end.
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


def allergen_keys(words: list[str]) -> list[str]:
    """Allergen words as the 11 keys ("soy" -> "soybeans", "tree nuts" -> "tree_nuts"), deduped in order.

    A word that maps to no key is kept as written (normalized), never dropped: the display's own
    synonym handling still reads it, and dropping it could hide a warning.
    """
    out = []
    for word in words:
        norm = normalize_source(word)
        key = norm.replace(" ", "_")
        out.append(key if key in ALLERGEN_KEYS else norm)
    return list(dict.fromkeys(k for k in out if k))


def gold_allergens(record: dict) -> tuple[list[str], list[str]]:
    """(definite, possible) for a gold record under ruling R46 (see import_gold)."""
    draft, gold = record["draft"], record["gold"]
    unclear = bool(gold["source_unclear"])
    v1 = allergen_keys(draft.get("allergens") or [])
    definite, possible = ([], v1) if unclear else (v1, [])
    required = allergen_keys(gold.get("required_allergens") or [])
    undisclosed = not required and unclear and not (draft.get("source_materials") or [])
    if not undisclosed:
        extra = allergen_keys([*required, *(gold.get("optional_allergens") or [])])
        possible = list(dict.fromkeys([*possible, *(k for k in extra if k not in definite)]))
    return definite, possible


def _gold_row(kb: KnowledgeBase, name: str, canonical: str) -> Ingredient | None:
    by_name = kb.session.scalar(select(Ingredient).where(Ingredient.canonical_name.in_([canonical, name])))
    if by_name is not None:
        return by_name
    return kb.session.scalar(
        select(Ingredient)
        .join(IngredientAlias, IngredientAlias.ingredient_id == Ingredient.id)
        .where(IngredientAlias.name.in_([canonical, name]))
        .limit(1)
    )


def _import_gold_record(kb: KnowledgeBase, record: dict) -> bool:
    draft, gold = record["draft"], record["gold"]
    name = normalize_name(record["name"])
    canonical = normalize_name(draft["canonical_name"])
    if not is_plausible_name(canonical):
        return False
    ing = _gold_row(kb, name, canonical)
    if ing is not None and ing.status != "pending_research":
        return False  # already researched or reviewed: never overwritten
    if ing is None:
        ing = Ingredient(canonical_name=canonical)
        kb.session.add(ing)
    elif ing.canonical_name != canonical and not kb.session.scalar(
        select(Ingredient.id).where(Ingredient.canonical_name == canonical)
    ):
        ing.canonical_name = canonical  # as retry_pending renames a filled row
    definite, possible = gold_allergens(record)
    ing.status = "ai"
    ing.short_label = draft.get("short_label") or None
    ing.step = int(gold["step"])
    ing.default_role = gold["role"]
    ing.primary_function = None
    ing.step_reason = draft.get("step_reason")
    ing.description = draft.get("description")
    ing.source_materials = list(draft.get("source_materials") or [])
    ing.allergens = definite
    ing.allergens_possible = possible
    ing.source_unclear = bool(gold["source_unclear"])
    ing.references = [
        {"title": r["title"], "url": r["url"], "check": "unverified-structural"}
        for r in draft.get("references") or []
        if is_code_built_ecfr(r.get("url", ""))
    ]
    ing.needs_review = False
    ing.review_note = None
    kb.session.flush()
    kb.add_aliases(ing, [canonical, name, *(draft.get("aliases") or [])])
    return True
