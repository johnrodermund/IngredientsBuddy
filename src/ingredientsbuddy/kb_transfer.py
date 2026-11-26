"""Portable ingredient knowledge base: `ib export-kb` writes JSON lines, `ib import-kb` upserts them.

Lets the owner seed and review locally, then copy the result to the live server. Embeddings and
`times_seen` are never exported (the importer recomputes embeddings; times_seen is per database).
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.embeddings import Embedder
from ingredientsbuddy.llm import ALLERGEN_KEYS
from ingredientsbuddy.models import Ingredient, IngredientAlias
from ingredientsbuddy.parsing import normalize_name

FORMAT = "ingredientsbuddy-kb"
VERSION = 1
EXPORT_STATUSES = ("ai", "reviewed")
# Content fields copied verbatim (reviewed_at is handled apart: it is a timestamp).
CONTENT_FIELDS = (
    "short_label",
    "step",
    "default_role",
    "step_reason",
    "description",
    "source_materials",
    "allergens",
    "allergens_possible",
    "primary_function",
    "source_unclear",
    "references",
    "status",
    "needs_review",
    "review_note",
)
EMBED_BATCH = 256


class KbFormatError(ValueError):
    """The file is not a knowledge-base export this version can read."""


def export_kb(session: Session, out: Path) -> int:
    """Write the header and one line per "ai" or "reviewed" ingredient; return the ingredient count."""
    rows = session.scalars(
        select(Ingredient).where(Ingredient.status.in_(EXPORT_STATUSES)).order_by(Ingredient.canonical_name)
    ).all()
    aliases: dict[int, list[str]] = {}
    for ingredient_id, name in session.execute(
        select(IngredientAlias.ingredient_id, IngredientAlias.name).order_by(IngredientAlias.name)
    ):
        aliases.setdefault(ingredient_id, []).append(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        header = {"format": FORMAT, "version": VERSION, "exported_at": datetime.now(UTC).isoformat()}
        f.write(json.dumps(header) + "\n")
        for ing in rows:
            record: dict[str, Any] = {
                "canonical_name": ing.canonical_name,
                "key": normalize_name(ing.canonical_name),
            }
            for field in CONTENT_FIELDS:
                record[field] = getattr(ing, field)
            record["reviewed_at"] = ing.reviewed_at.isoformat() if ing.reviewed_at else None
            record["aliases"] = aliases.get(ing.id, [])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)


@dataclass
class ImportReport:
    inserted: int = 0
    updated: int = 0
    skipped_reviewed: int = 0
    alias_conflicts: int = 0
    aliases_added: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.inserted or self.updated or self.aliases_added)


def read_kb(path: Path) -> list[dict[str, Any]]:
    """Validate the header and every record; return the records. Raises KbFormatError."""
    with path.open(encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    try:
        header = json.loads(lines[0]) if lines else None
    except json.JSONDecodeError:
        header = None
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise KbFormatError(f"{path} is not an {FORMAT} file (bad or missing header line)")
    if header.get("version") != VERSION:
        raise KbFormatError(f"unsupported {FORMAT} version {header.get('version')!r}; expected {VERSION}")
    records = []
    for n, line in enumerate(lines[1:], start=2):
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError("not an object")
            if not normalize_name(str(record["canonical_name"])):
                raise ValueError("empty canonical_name")
            if record["status"] not in EXPORT_STATUSES:
                raise ValueError(f"status {record['status']!r}")
            for field in (*CONTENT_FIELDS, "reviewed_at", "aliases"):
                if field not in record:
                    raise KeyError(field)
            _reviewed_at(record)
            _check_lists(record)
        except (ValueError, TypeError, KeyError) as e:
            raise KbFormatError(f"line {n} of {path} is not a valid ingredient record: {e!r}") from e
        records.append(record)
    return records


def _check_lists(record: dict[str, Any]) -> None:
    for field in ("source_materials", "allergens", "allergens_possible", "aliases"):
        value = record[field]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{field} must be a list of strings")
    for field in ("allergens", "allergens_possible"):
        bad = [k for k in record[field] if k not in ALLERGEN_KEYS]
        if bad:
            raise ValueError(f"{field} has unknown allergen key(s) {bad}")
    if not isinstance(record["references"], list):
        raise ValueError("references must be a list")


def _reviewed_at(record: dict[str, Any]) -> datetime | None:
    value = record["reviewed_at"]
    return datetime.fromisoformat(value) if value else None


def _content(record: dict[str, Any]) -> dict[str, Any]:
    values = {f: record[f] for f in CONTENT_FIELDS}
    values["reviewed_at"] = _reviewed_at(record)
    return values


def _merge_allergens(ing: Ingredient, values: dict[str, Any]) -> dict[str, Any]:
    """Both rows "ai": definite is the union, possible is the union minus definite."""
    definite = list(dict.fromkeys([*ing.allergens, *values["allergens"]]))
    possible = [k for k in dict.fromkeys([*ing.allergens_possible, *values["allergens_possible"]]) if k not in definite]
    return {**values, "allergens": definite, "allergens_possible": possible}


def _same(ing: Ingredient, values: dict[str, Any]) -> bool:
    return all(getattr(ing, f) == v for f, v in values.items())


def _assign(ing: Ingredient, values: dict[str, Any]) -> None:
    for field, value in values.items():
        setattr(ing, field, value)


def import_kb(session: Session, embedder: Embedder, path: Path) -> ImportReport:
    """Upsert every exported ingredient by normalized key; commit once at the end.

    - No row: insert. A pending_research or "ai" row: its content fields are overwritten (times_seen kept).
    - A "reviewed" row: overwritten only by a "reviewed" record with a newer reviewed_at, otherwise
      skipped (counted when the record differs). An AI record never replaces a reviewed row.
    - Aliases are merged, never removed. An alias that already belongs to another ingredient, or
      equals another incoming ingredient's own key, is a conflict and is skipped.
    Idempotent: a second run changes nothing.
    """
    records = read_kb(path)
    report = ImportReport()
    keys = {normalize_name(r["canonical_name"]) for r in records}
    try:
        by_key: dict[str, Ingredient] = {}
        for record in records:
            key = normalize_name(record["canonical_name"])
            values = _content(record)
            ing = session.scalar(select(Ingredient).where(Ingredient.canonical_name == key))
            if ing is None:  # a key that is already another ingredient's alias updates that ingredient
                ing = session.scalar(
                    select(Ingredient)
                    .join(IngredientAlias, IngredientAlias.ingredient_id == Ingredient.id)
                    .where(IngredientAlias.name == key)
                )
            if ing is not None and ing.status == "ai" and record["status"] == "ai":
                values = _merge_allergens(ing, values)  # never drop an allergen warning (R48)
            if ing is None:
                ing = Ingredient(canonical_name=key, **values)
                session.add(ing)
                report.inserted += 1
            elif _same(ing, values):
                pass
            elif ing.status != "reviewed":
                _assign(ing, values)
                report.updated += 1
            else:
                incoming = values["reviewed_at"]
                newer = (
                    record["status"] == "reviewed"
                    and incoming is not None
                    and (ing.reviewed_at is None or incoming > ing.reviewed_at)
                )
                if newer:
                    _assign(ing, values)
                    report.updated += 1
                else:
                    report.skipped_reviewed += 1
            by_key[key] = ing
        session.flush()

        # Aliases: decide owners first, then embed the new names in batches.
        def alias_list(record: dict[str, Any]) -> list[str]:
            names = map(normalize_name, [record["canonical_name"], *record["aliases"]])
            return list(dict.fromkeys(n for n in names if n))

        all_names = {a for r in records for a in alias_list(r)}
        owners = dict(
            session.execute(
                select(IngredientAlias.name, IngredientAlias.ingredient_id).where(
                    IngredientAlias.name.in_(all_names)
                )
            ).all()
        )
        claimed: dict[str, str] = {}
        wanted: list[tuple[str, Ingredient]] = []
        for record in records:
            key = normalize_name(record["canonical_name"])
            ing = by_key[key]
            for alias in alias_list(record):
                if alias in owners:
                    if owners[alias] != ing.id:
                        report.alias_conflicts += 1
                    continue
                if (alias in keys and alias != key) or claimed.get(alias, key) != key:
                    report.alias_conflicts += 1
                    continue
                if alias not in claimed:
                    claimed[alias] = key
                    wanted.append((alias, ing))
        for chunk in _chunks(wanted, EMBED_BATCH):
            vectors = embedder.embed([alias for alias, _ in chunk])
            for (alias, ing), vector in zip(chunk, vectors, strict=True):
                session.execute(
                    insert(IngredientAlias)
                    .values(ingredient_id=ing.id, name=alias, embedding=vector)
                    .on_conflict_do_nothing(index_elements=["name"])
                )
                report.aliases_added += 1
        session.commit()
    except Exception:
        session.rollback()
        raise
    return report


def _chunks(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]
