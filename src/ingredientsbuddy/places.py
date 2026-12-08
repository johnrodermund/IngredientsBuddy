"""Places: the bundled gazetteer that turns place text into map points.

Pure: no network, no model, no database. `content/places.yaml` is read once at import.

- `resolve` reads place lists such as Open Food Facts' `origins` ("Plano, Texas, USA",
  "en:united-states") into gazetteer places, plus the parts that matched nothing.
- `mentions` says whether a text names a place, for checking that a cited page says what a finding
  claims.
"""

from __future__ import annotations

import re
import unicodedata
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
_DASHES = re.compile("[\u2010-\u2015\u2212]")
_NON_BEFORE = re.compile(r"(?<!\w)non[- ]$")  # "non-EU", "non EU": the name is negated


def normalize_text(text: str) -> str:
    """The one normaliser for comparing place text with quotes: NFKC, every Unicode dash or hyphen
    as "-", soft hyphens removed, each whitespace run one space, casefolded."""
    text = _DASHES.sub("-", unicodedata.normalize("NFKC", text).replace("\u00ad", ""))
    return _SPACES.sub(" ", text).strip().casefold()


def negated(text: str, start: int) -> bool:
    """Whether the match at `start` in normalised `text` comes right after "non-" or "non "."""
    return _NON_BEFORE.search(text[:start]) is not None


def _clean(text: str) -> str:
    """Normalised (`normalize_text`), hyphens read as spaces, one space between words."""
    text = normalize_text(text).replace("’", "'").replace("-", " ")
    return _SPACES.sub(" ", text).strip()


def _normalize(text: str) -> str:
    """A place part, cleaned, without a language prefix."""
    return _clean(_LANG_PREFIX.sub("", unicodedata.normalize("NFC", text).lower().strip()))


@dataclass(frozen=True)
class _Gazetteer:
    places: tuple[Place, ...]
    by_key: dict[str, Place]
    by_name: dict[str, tuple[Place, ...]]  # names, aliases and resolve-only aliases
    by_code: dict[str, Place]  # two-letter state codes, lower case
    mention_keys: dict[str, frozenset[str]]  # names and aliases -> place keys
    mention_pattern: re.Pattern[str]  # every mention term, longest first


def _load(path: Path = GAZETTEER) -> _Gazetteer:
    """Reads the gazetteer. Raises on a duplicate key, or a name shared other than by one state
    and one non-state ("Georgia")."""
    data = yaml.safe_load(path.read_text("utf-8"))
    entries: list[tuple[Kind, dict]] = [
        *(("country", e) for e in data["countries"] or ()),
        *(("state", e) for e in data["states"] or ()),
        *(("region", e) for e in data["regions"] or ()),
    ]
    all_places: list[Place] = []
    by_key: dict[str, Place] = {}
    by_name: dict[str, list[Place]] = {}
    by_code: dict[str, Place] = {}
    mention_keys: dict[str, set[str]] = {}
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
            mention_keys.setdefault(term, set()).add(key)
        for term in dict.fromkeys([*terms, *(_normalize(t) for t in e.get("resolve_aliases", []))]):
            by_name.setdefault(term, []).append(place)
        if kind == "state":
            by_code[str(e["code"]).lower()] = place
    for term, owners in by_name.items():
        kinds = sorted(p.kind == "state" for p in owners)
        if len(owners) > 1 and kinds != [False, True]:
            raise ValueError(f"places.yaml: {term!r} names {', '.join(p.key for p in owners)}")
    words = sorted(mention_keys, key=len, reverse=True)
    alternatives = "|".join(r"\s+".join(map(re.escape, t.split(" "))) for t in words)
    return _Gazetteer(
        tuple(all_places),
        by_key,
        {t: tuple(ps) for t, ps in by_name.items()},
        by_code,
        {t: frozenset(ks) for t, ks in mention_keys.items()},
        re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)"),
    )


_G = _load()
ALL_PLACES = _G.places
_BY_NAME = _G.by_name
_COUNTRY_CODES = frozenset(p.key for p in ALL_PLACES if p.kind == "country")


def get(key: str) -> Place | None:
    return _G.by_key.get(key)


def _parts(entry: str) -> list[tuple[str, bool]]:
    """An entry's parts, normalized, each with whether a comma came right before it.

    Splits on commas and semicolons, then on " and ", but keeps a known name whole: two
    comma-separated pieces that form one ("Washington, D.C.") and a part that is one
    ("Bosnia and Herzegovina").
    """
    pieces = _SEPARATOR.split(entry)  # [part, sep, part, sep, part, ...]
    parts = [(_normalize(pieces[i]), i > 0 and pieces[i - 1] == ",") for i in range(0, len(pieces), 2)]
    merged: list[tuple[str, bool]] = []
    for part, after_comma in parts:
        if after_comma and merged and f"{merged[-1][0]}, {part}" in _BY_NAME:
            merged[-1] = (f"{merged[-1][0]}, {part}", merged[-1][1])
        else:
            merged.append((part, after_comma))
    out: list[tuple[str, bool]] = []
    for part, after_comma in merged:
        if part in _BY_NAME:
            out.append((part, after_comma))
            continue
        for j, sub in enumerate(_AND.split(part)):
            out.append((_normalize(sub), after_comma and j == 0))
    return out


def _match(part: str, after_comma: bool, us_named: bool, us_context: bool) -> Place | None:
    candidates = _BY_NAME.get(part)
    if candidates:
        if len(candidates) > 1:  # "Georgia": the state only beside a US name or another state
            state = next(p for p in candidates if p.kind == "state")
            other = next(p for p in candidates if p.kind != "state")
            return state if us_context else other
        return candidates[0]
    code = part.rstrip(".")
    if len(code) != 2:
        return None
    # "Toronto, CA" is Canada more often than California: a code that is also a country code
    # needs a US name in the entry; others ("Plano, TX") need only the comma.
    if us_named or (after_comma and code not in _COUNTRY_CODES):
        return _G.by_code.get(code)
    return None


def resolve(texts: Iterable[str]) -> Resolved:
    """Gazetteer places named in `texts`, in order, without duplicates, plus showable leftovers.

    A state drops its own country ("Plano, Texas, USA" is Texas). A two-letter state code counts
    only after a comma or beside a US name in the same entry, so "IN" and "OR" are not read from
    words; one that is also a country code ("DE", "CA") needs the US name. Unmatched parts are
    kept only when short and digit-free, so addresses drop out.
    """
    found: list[Place] = []
    unmatched: list[str] = []
    for entry in texts:
        parts = [(p, c) for p, c in _parts(entry) if p not in JUNK]
        named = [_BY_NAME.get(part, ()) for part, _ in parts]
        us_named = any(p.key == "us" for ps in named for p in ps)
        us_context = us_named or any(len(ps) == 1 and ps[0].kind == "state" for ps in named)
        for part, after_comma in parts:
            place = _match(part, after_comma, us_named, us_context)
            if place is not None:
                if place not in found:
                    found.append(place)
            elif len(part) <= MAX_UNMATCHED and not any(ch.isdigit() for ch in part) and part not in unmatched:
                unmatched.append(part)
    state_countries = {p.country for p in found if p.kind == "state"}
    kept = tuple(p for p in found if not (p.kind == "country" and p.key in state_countries))
    return Resolved(kept, tuple(unmatched))


def namesakes(place: Place) -> tuple[Place, ...]:
    """The other places sharing a name or alias with `place` (Georgia the state and the country)."""
    return tuple(dict.fromkeys(
        p for ps in _G.by_name.values() if place in ps for p in ps if p != place
    ))


def _mentioned(text: str) -> set[str]:
    """Keys of the places `text` names (see `mentions`)."""
    cleaned = _clean(text)
    terms = [
        _G.mention_keys[m.group(0)]
        for m in _G.mention_pattern.finditer(cleaned)
        if not negated(cleaned, m.start())
    ]
    # A name shared by a state and a country ("Georgia") is the state only beside a US name or
    # another US state or region, as in `resolve`.
    us_context = any(
        len(keys) == 1 and (k == "us" or _G.by_key[k].country == "us") for keys in terms for k in keys
    )
    found: set[str] = set()
    for keys in terms:
        if len(keys) > 1:
            found |= {k for k in keys if (_G.by_key[k].kind == "state") == us_context}
        else:
            found |= keys
    return found


def mentions(text: str, place: Place) -> bool:
    """Whether `text` names `place` (its name or an alias) as whole words, ignoring case.

    A name inside a longer gazetteer name does not count: "New Mexico" does not mention Mexico,
    nor "West Virginia" Virginia, nor does a name right after "non-" or "non " ("non-EU honeys";
    "non-West Virginia" mentions neither Virginia). A name shared by a state and a country is the
    state only when the text also names the US or another US state. Two-letter state codes and
    resolve-only aliases ("us") are never used: they are ordinary words.
    """
    return place.key in _mentioned(text)
