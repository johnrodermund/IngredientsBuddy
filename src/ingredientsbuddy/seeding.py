"""Seed the shared ingredient knowledge base ahead of time: seed list, cost estimate, direct run, batches."""

import csv
import json
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy.categories import duckdb_connect
from ingredientsbuddy.config import Settings
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import (
    IngredientDraft,
    LLMUnavailable,
    _research_prompt,
    _text,
    _usage,
    build_research_request,
    draft_schema,
)
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.parsing import is_plausible_name, normalize_name

# Column names of the OFF food.parquet export (like categories.py, not checked against the real file).
COL_COUNTRIES = "countries_tags"
COL_INGREDIENTS = "ingredients_tags"
COL_ADDITIVES = "additives_tags"
US_TAG = "en:united-states"

BATCH_PRICE_FACTOR = 0.5  # Message Batches bill at half price
SEED_COLUMNS = ["name", "kind", "count"]
APPROX_USD_PER_NAME = 0.01  # rough direct-research cost, only for the pre-sample notice


def sample_notice(sample: int) -> str:
    return f"Researching {sample} names directly to measure cost (~${sample * APPROX_USD_PER_NAME:.2f})..."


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
    top: int = 3000,
    additive_names: Mapping[str, str] | None = None,
) -> int:
    """Write every additive seen in US products plus the top `top` ingredients; return the row count.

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

    rows: dict[str, tuple[str, int]] = {}
    for tag, n in additive_rows:
        name = additive_names.get(tag, tag_to_name(tag)).strip().lower()
        if name and name not in rows:
            rows[name] = ("additive", n)
    kept = 0
    for tag, n in ingredient_rows:
        if kept >= top:
            break
        name = tag_to_name(tag)
        if name and name not in rows:
            rows[name] = ("ingredient", n)
            kept += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SEED_COLUMNS)
        for name, (kind, n) in rows.items():
            writer.writerow([name, kind, n])
    return len(rows)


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
    projected_batch_usd: float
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
    """Research `sample` unknown names directly (they are stored) and project the cost of the rest."""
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
    return Estimate(sampled, mean, remaining, projected, projected * BATCH_PRICE_FACTOR, reliable)


# -- message batches -----------------------------------------------------------


def submit_batch(client: anthropic.Anthropic, names: list[str], settings: Settings, map_path: Path) -> str:
    """Submit one Message Batches request per name; write the custom_id -> name map; return the batch id.

    Uses the v2 prompt, schema and research model (the same builder as direct research). No
    fallbacks and no fallback beta: the Batches API rejects them.
    """
    system = _research_prompt()
    schema = draft_schema()
    id_to_name: dict[str, str] = {}
    requests = []
    for i, name in enumerate(n for n in names if is_plausible_name(normalize_name(n))):
        custom_id = f"ing-{i:06d}"
        id_to_name[custom_id] = name
        params = build_research_request(settings, system, name, schema)
        requests.append(Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(**params)))
    batch = client.messages.batches.create(requests=requests)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(id_to_name, indent=1), encoding="utf-8")
    _collected_path(map_path).unlink(missing_ok=True)  # custom ids restart at 0 for every batch
    return batch.id


def collect_batch(kb: KnowledgeBase, client: Any, batch_id: str, map_path: Path) -> SeedReport:
    """Store a finished batch's drafts; errored, expired, refused or invalid results become pending_research."""
    report = SeedReport()
    status = client.messages.batches.retrieve(batch_id).processing_status
    if status != "ended":
        print(f"batch {batch_id} is {status}, not ended; try again later")
        return report
    id_to_name: dict[str, str] = json.loads(map_path.read_text("utf-8"))
    done_path = _collected_path(map_path)
    collected = _read_collected(done_path, batch_id)
    try:
        _collect_results(kb, client, batch_id, id_to_name, collected, report)
    finally:
        done_path.write_text(json.dumps({"batch_id": batch_id, "ids": sorted(collected)}), encoding="utf-8")
    return report


def _collected_path(map_path: Path) -> Path:
    return map_path.with_name(map_path.name + ".collected")


def _read_collected(path: Path, batch_id: str) -> set[str]:
    """Ids already collected for THIS batch; a record left by another batch is ignored."""
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text("utf-8"))
    except ValueError:
        return set()
    if not isinstance(data, dict) or data.get("batch_id") != batch_id:
        return set()
    return set(data.get("ids", []))


def _collect_results(
    kb: KnowledgeBase,
    client: Any,
    batch_id: str,
    id_to_name: dict[str, str],
    collected: set[str],
    report: SeedReport,
) -> None:
    for item in client.messages.batches.results(batch_id):
        name = id_to_name.get(item.custom_id)  # matched by custom_id, never by position
        if name is None or item.custom_id in collected:  # a re-run never records spend twice
            continue
        draft = None
        if item.result.type == "succeeded":
            message = item.result.message
            usage = replace(_usage(kb.settings.research_model, message, kb.settings), price_factor=BATCH_PRICE_FACTOR)
            report.spent_usd += kb.budget.record(usage)
            if message.stop_reason not in ("refusal", "max_tokens"):
                try:
                    draft = IngredientDraft.model_validate_json(_text(message))
                except ValidationError:
                    draft = None
        try:
            if draft is not None:
                kb.store_draft(draft, name)
                report.researched += 1
            else:
                if not is_known(kb.session, normalize_name(name)):
                    kb.mark_pending(name)
                report.pending += 1
            kb.session.commit()
            collected.add(item.custom_id)
        except Exception:
            kb.session.rollback()
            raise
