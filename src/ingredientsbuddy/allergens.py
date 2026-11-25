"""Common-allergen check: a fixed list of 11 allergens, three states, never "safe".

Anti-goal: a missed allergen. "not_found" means nothing we looked at pointed to the
allergen, not that it is absent, so anything we could not check is reported in
`unchecked`, and when in doubt we flag.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ingredientsbuddy.types import ResolvedItem

State = Literal["contains", "may_contain", "not_found"]


@dataclass(frozen=True)
class AllergenDef:
    key: str
    label: str
    sources: frozenset[str]
    off_tags: frozenset[str]


def _fs(*xs: str) -> frozenset[str]:
    return frozenset(xs)


# Tree nuts: coconut is deliberately excluded. FDA's 2025 guidance says coconut is no
# longer listed as a tree nut.
ALLERGENS: list[AllergenDef] = [
    AllergenDef("milk", "Milk", _fs("milk", "whey", "casein", "caseinate", "butter", "cream",
                                    "cheese", "lactose", "ghee", "yogurt"), _fs("en:milk")),
    AllergenDef("eggs", "Eggs", _fs("egg", "albumin", "egg white", "egg yolk"), _fs("en:eggs")),
    AllergenDef("fish", "Fish", _fs("fish", "salmon", "tuna", "cod", "anchovy", "tilapia", "pollock"),
                _fs("en:fish")),
    AllergenDef("shellfish", "Shellfish", _fs("shrimp", "crab", "lobster", "crayfish", "clam",
                                              "oyster", "mussel", "scallop"),
                _fs("en:crustaceans", "en:molluscs")),
    AllergenDef("tree_nuts", "Tree nuts", _fs("almond", "cashew", "walnut", "pecan", "pistachio",
                                              "hazelnut", "macadamia", "brazil nut", "pine nut"),
                _fs("en:nuts")),
    AllergenDef("peanuts", "Peanuts", _fs("peanut", "groundnut"), _fs("en:peanuts")),
    AllergenDef("wheat", "Wheat", _fs("wheat", "durum", "semolina", "farina", "spelt"),
                _fs("en:wheat")),
    AllergenDef("soybeans", "Soybeans", _fs("soybeans", "soybean", "soya", "soy lecithin",
                                            "edamame", "tofu"), _fs("en:soybeans")),
    AllergenDef("sesame", "Sesame", _fs("sesame", "tahini"), _fs("en:sesame-seeds")),
    AllergenDef("gluten", "Gluten", _fs("wheat", "barley", "rye", "spelt", "triticale", "malt"),
                _fs("en:gluten")),
    # Dextrose is usually corn-derived but is deliberately not a name-matched word: it only
    # counts when research lists corn among its source materials.
    AllergenDef("corn", "Corn", _fs("corn", "maize", "cornstarch", "corn syrup"), _fs("en:maize")),
]

# Oats are only ever a possible source of gluten (cross-contact), never a definite one.
_POSSIBLE_ONLY: dict[str, frozenset[str]] = {"gluten": _fs("oat")}

_SYNONYMS = {"maize": "corn", "soy": "soybeans", "dairy": "milk"}

# Plant "milks", non-dairy "butters" and cream of tartar must not count as dairy.
_NOT_DAIRY = re.compile(
    r"\b(?:(?:almond|coconut|oat|soy|soya|rice|cashew|hazelnut|pea|hemp|flax) milk"
    r"|(?:cocoa|cacao|shea|almond|peanut|cashew|nut|seed|sunflower|coconut|apple) butter"
    r"|cream of tartar|coconut cream)s?\b"
)
_MAY_CONTAIN = re.compile(r"may\s+contain")


def normalize_source(s: str) -> str:
    s = " ".join(s.lower().split())
    return _SYNONYMS.get(s, s)


def _pattern(words: frozenset[str]) -> re.Pattern[str]:
    """Word-boundary match, tolerant of a simple trailing plural (egg/eggs)."""
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"\b(?:{alts})s?\b")


def _definite_words(a: AllergenDef) -> frozenset[str]:
    # Include the raw synonyms (soy, maize, dairy) that normalize to this allergen's sources.
    extra = {raw for raw, norm in _SYNONYMS.items() if norm in a.sources or norm == a.key}
    return a.sources | frozenset(extra)


_DEFINITE = {a.key: _pattern(_definite_words(a)) for a in ALLERGENS}
_POSSIBLE = {k: _pattern(v) for k, v in _POSSIBLE_ONLY.items()}


def _hits(a: AllergenDef, text: str) -> tuple[bool, bool]:
    """(definite match, possible-only match) of an allergen's words in free text."""
    t = _NOT_DAIRY.sub(" ", " ".join(text.lower().split()))
    poss = _POSSIBLE.get(a.key)
    return bool(_DEFINITE[a.key].search(t)), bool(poss and poss.search(t))


@dataclass
class AllergenResult:
    key: str
    label: str
    state: State
    because: list[str]


@dataclass
class AllergenReport:
    results: list[AllergenResult]
    unchecked: list[str]


def _label_states(a: AllergenDef, text: str) -> tuple[bool, bool]:
    """(contains, may_contain) for label text. Words after "may contain" are only possible."""
    m = _MAY_CONTAIN.search(text.lower())
    before, after = (text[: m.start()], text[m.end():]) if m else (text, "")
    d_before, p_before = _hits(a, before)
    d_after, p_after = _hits(a, after)
    return d_before, p_before or d_after or p_after


def check_allergens(
    items: list[ResolvedItem], off_allergens: list[str], off_traces: list[str]
) -> AllergenReport:
    contains: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    may: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    unchecked: list[str] = []

    for it in items:
        name = it.parsed.name
        unclear = it.info.source_unclear or it.parsed.unclear
        terms = [normalize_source(s) for s in (*it.info.source_materials, *it.info.allergens)]
        label_hit = False

        for a in ALLERGENS:
            for term in terms:
                definite, possible = _hits(a, term)
                if definite and not unclear:
                    contains[a.key].append(f"{name}: source material {term}")
                elif definite or possible:
                    may[a.key].append(f"{name}: possible source {term} (source unclear)")
            for text, reason in (
                (name, f"{name} (named on label)"),
                (it.parsed.note, f"{name} (label note: {it.parsed.note})"),
            ):
                if not text:
                    continue
                c, m = _label_states(a, text)
                label_hit = label_hit or c or m
                if c:
                    contains[a.key].append(reason)
                if m:
                    may[a.key].append(reason)

        no_info = not terms and not label_hit
        if (it.info.status == "pending_research" or no_info) and name not in unchecked:
            unchecked.append(name)

    off_a = {t.lower() for t in off_allergens}
    off_t = {t.lower() for t in off_traces}
    for a in ALLERGENS:
        if a.off_tags & off_a:
            contains[a.key].append("Open Food Facts allergen data")
        if a.off_tags & off_t:
            may[a.key].append("Open Food Facts traces data")

    groups: dict[str, list[AllergenResult]] = {"contains": [], "may_contain": [], "not_found": []}
    for a in ALLERGENS:
        if contains[a.key]:
            state: State = "contains"
            because = list(dict.fromkeys(contains[a.key] + may[a.key]))
        elif may[a.key]:
            state, because = "may_contain", list(dict.fromkeys(may[a.key]))
        else:
            state, because = "not_found", []
        groups[state].append(AllergenResult(a.key, a.label, state, because))

    return AllergenReport(
        results=groups["contains"] + groups["may_contain"] + groups["not_found"],
        unchecked=unchecked,
    )
