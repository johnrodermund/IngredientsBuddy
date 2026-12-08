"""Places: the bundled gazetteer that turns place text into map points.

Pure: no network, no model, no database. `content/places.yaml` is read once at import.

- `resolve` reads place lists such as Open Food Facts' `origins` ("Plano, Texas, USA",
  "en:united-states") into gazetteer places, plus the parts that matched nothing.
- `mentions` says whether a text names a place, for checking that a cited page says what a finding
  claims.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

GAZETTEER = Path(__file__).parent / "content" / "places.yaml"

Kind = Literal["country", "state", "region"]

JUNK = frozenset({"", "unknown", "unspecified", "n/a", "various", "other"})
MAX_UNMATCHED = 60  # longer unmatched text is never shown; so is any with a digit (addresses)


@dataclass(frozen=True)
class Place:
    key: str  # "us", "us-mn", "region:us-midwest"
    name: str
    kind: Kind
    lat: float
    lon: float
    country: str | None  # a country's own key; a state's country; None for a multi-country region


@dataclass(frozen=True)
class Resolved:
    places: tuple[Place, ...]
    unmatched: tuple[str, ...]


_LANG_PREFIX = re.compile(r"^[a-z]{2}:\s*")  # Open Food Facts tags: "en:united-states"
_SEPARATOR = re.compile(r"\s*([,;])\s*")
_AND = re.compile(r"\s+and\s+")
_SPACES = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Lower-cased and trimmed, without a language prefix, hyphens read as spaces."""
    text = _LANG_PREFIX.sub("", text.lower().strip())
    text = text.replace("’", "'").replace("-", " ")
    return _SPACES.sub(" ", text).strip()


def _load() -> tuple[
    tuple[Place, ...], dict[str, Place], dict[str, list[Place]], dict[str, Place], dict[str, re.Pattern[str]]
]:
    data = yaml.safe_load(GAZETTEER.read_text("utf-8"))
    entries: list[tuple[Kind, dict]] = [
        *(("country", e) for e in data["countries"]),
        *(("state", e) for e in data["states"]),
        *(("region", e) for e in data["regions"]),
    ]
    all_places: list[Place] = []
    by_key: dict[str, Place] = {}
    by_name: dict[str, list[Place]] = {}
    by_code: dict[str, Place] = {}
    patterns: dict[str, re.Pattern[str]] = {}
    for kind, e in entries:
        key = str(e["key"])
        if key in by_key:
            raise ValueError(f"places.yaml: duplicate key {key!r}")
        country = {"country": key, "state": "us"}.get(kind, e.get("country"))
        place = Place(key, e["name"], kind, float(e["lat"]), float(e["lon"]), country)
        all_places.append(place)
        by_key[key] = place
        terms = list(dict.fromkeys(_normalize(t) for t in [e["name"], *e.get("aliases", [])]))
        for term in terms:
            by_name.setdefault(term, []).append(place)
        if kind == "state":
            by_code[str(e["code"]).lower()] = place
        words = "|".join(r"\s+".join(map(re.escape, t.split(" "))) for t in terms)
        patterns[key] = re.compile(rf"(?<!\w)(?:{words})(?!\w)")
    return tuple(all_places), by_key, by_name, by_code, patterns


ALL_PLACES, _BY_KEY, _BY_NAME, _BY_CODE, _PATTERNS = _load()


def get(key: str) -> Place | None:
    return _BY_KEY.get(key)


def _parts(entry: str) -> list[tuple[str, bool]]:
    """An entry's parts, normalized, each with whether a comma came right before it.

    Splits on commas and semicolons, then on " and ", unless the whole entry or part is a known
    name ("Washington, D.C.", "Bosnia and Herzegovina").
    """
    whole = _normalize(entry)
    if whole in _BY_NAME:
        return [(whole, False)]
    pieces = _SEPARATOR.split(entry)  # [part, sep, part, sep, part, ...]
    out: list[tuple[str, bool]] = []
    for i in range(0, len(pieces), 2):
        after_comma = i > 0 and pieces[i - 1] == ","
        part = _normalize(pieces[i])
        if part in _BY_NAME:
            out.append((part, after_comma))
            continue
        for j, sub in enumerate(_AND.split(part)):
            out.append((sub.strip(), after_comma and j == 0))
    return out


def _match(part: str, after_comma: bool, us_named: bool) -> Place | None:
    candidates = _BY_NAME.get(part)
    if candidates:
        if len(candidates) > 1:  # "Georgia": the state only beside a US name
            states = [p for p in candidates if p.kind == "state"]
            others = [p for p in candidates if p.kind != "state"]
            return (states if us_named and states else others or states)[0]
        return candidates[0]
    code = part.rstrip(".")
    if len(code) == 2 and (after_comma or us_named):
        return _BY_CODE.get(code)
    return None


def resolve(texts: Iterable[str]) -> Resolved:
    """Gazetteer places named in `texts`, in order, without duplicates, plus showable leftovers.

    A state drops its own country ("Plano, Texas, USA" is Texas). A two-letter state code counts
    only after a comma or beside a US name in the same entry, so "IN" and "OR" are not read from
    words. Unmatched parts are kept only when short and digit-free, so addresses drop out.
    """
    found: list[Place] = []
    unmatched: list[str] = []
    for entry in texts:
        parts = [(p, c) for p, c in _parts(entry) if p not in JUNK]
        us_named = any(p.key == "us" for part, _ in parts for p in _BY_NAME.get(part, ()))
        for part, after_comma in parts:
            place = _match(part, after_comma, us_named)
            if place is not None:
                if place not in found:
                    found.append(place)
            elif len(part) <= MAX_UNMATCHED and not any(ch.isdigit() for ch in part) and part not in unmatched:
                unmatched.append(part)
    state_countries = {p.country for p in found if p.kind == "state"}
    kept = tuple(p for p in found if not (p.kind == "country" and p.key in state_countries))
    return Resolved(kept, tuple(unmatched))


def mentions(text: str, place: Place) -> bool:
    """Whether `text` names `place` (its name or an alias) as whole words, ignoring case.

    Two-letter state codes are never used: "IN" and "OR" are ordinary words.
    """
    normalized = _SPACES.sub(" ", text.lower().replace("’", "'").replace("-", " "))
    return _PATTERNS[place.key].search(normalized) is not None
