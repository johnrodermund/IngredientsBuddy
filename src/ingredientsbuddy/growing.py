"""Typical growing regions: where each source crop is usually grown.

Pure: `content/growing_regions.yaml` is read once at import and a bad file raises then, naming
the entry's crop. The places are generic: they say nothing about any one product.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ingredientsbuddy import places
from ingredientsbuddy.places import Place
from ingredientsbuddy.sourcing import same_source

TABLE = Path(__file__).parent / "content" / "growing_regions.yaml"

MAX_PLACES = 5

# The table is a draft until its owner has checked `content/growing_regions.yaml` against the cited
# statistics; the owner sets this to False then. While True, the explainer page and the open-data
# export say the table is a draft and not verified.
DRAFT = True


@dataclass(frozen=True)
class GrowingEntry:
    crop: str
    names: tuple[str, ...]  # the crop first, then its other spellings
    places: tuple[Place, ...]  # 1 to MAX_PLACES
    note: str
    references: tuple[tuple[str, str], ...]  # (title with its year, https URL)


def _entry(e: object) -> GrowingEntry:
    if not isinstance(e, dict):
        raise ValueError(f"growing_regions.yaml: an entry is not a mapping: {e!r}")
    crop = str(e.get("crop") or "").strip()
    if not crop:
        raise ValueError(f"growing_regions.yaml: an entry has no crop: {e!r}")

    def bad(why: str) -> ValueError:
        return ValueError(f"growing_regions.yaml: {crop}: {why}")

    def as_list(field: str) -> list:
        value = e.get(field)
        if value is None:
            return []
        if not isinstance(value, list):
            raise bad(f"{field} must be a list, not {value!r}")
        return value

    names = tuple(dict.fromkeys([crop, *(str(n).strip() for n in as_list("names"))]))
    if not all(names):
        raise bad("empty name")
    keys = [str(k) for k in as_list("places")]
    if not 1 <= len(keys) <= MAX_PLACES:
        raise bad(f"needs 1 to {MAX_PLACES} places, has {len(keys)}")
    if "us" in keys:
        raise bad("use the main US region or states, not the US country point")
    found = [places.get(k) for k in keys]
    if None in found:
        raise bad(f"unknown place {keys[found.index(None)]!r}")
    if len(set(keys)) != len(keys):
        raise bad("a place is listed twice")
    note = str(e.get("note") or "").strip()
    if not note:
        raise bad("empty note")
    references = []
    for r in as_list("references"):
        if not isinstance(r, dict):
            raise bad(f"a reference is not a mapping: {r!r}")
        title, url, year = str(r.get("title") or "").strip(), str(r.get("url") or ""), r.get("year")
        if not title or not url.startswith("https://") or not isinstance(year, int):
            raise bad(f"a reference needs a title, an https url and a year: {r!r}")
        references.append((f"{title} ({year})", url))
    if not references:
        raise bad("no reference")
    return GrowingEntry(crop, names, tuple(p for p in found if p is not None), note, tuple(references))


def _load(path: Path = TABLE) -> tuple[GrowingEntry, ...]:
    """Reads the table. Raises on a bad entry, a crop listed twice, or a spelling two crops share."""
    out: list[GrowingEntry] = []
    for e in yaml.safe_load(path.read_text("utf-8")) or ():
        entry = _entry(e)
        for prior in out:
            if prior.crop == entry.crop:
                raise ValueError(f"growing_regions.yaml: {entry.crop}: listed twice")
            shared = next((n for n in entry.names for m in prior.names if same_source(n, m)), None)
            if shared is not None:
                raise ValueError(f"growing_regions.yaml: {entry.crop}: {shared!r} also names {prior.crop}")
        out.append(entry)
    return tuple(out)


_ENTRIES = _load()


def entries() -> tuple[GrowingEntry, ...]:
    """Every entry, in file order."""
    return _ENTRIES


def entry_for(source_material: str) -> GrowingEntry | None:
    """The first entry one of whose names is the same source as `source_material`."""
    if not source_material.strip():
        return None
    return next((e for e in _ENTRIES if any(same_source(source_material, n) for n in e.names)), None)
