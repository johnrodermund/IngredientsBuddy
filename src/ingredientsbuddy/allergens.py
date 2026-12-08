"""Common-allergen check: a fixed list of 11 allergens, three states, never "safe".

Anti-goal: a missed allergen. "not_found" means nothing we looked at pointed to the
allergen, not that it is absent, so anything we could not check is reported in
`unchecked`, and when in doubt we flag.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from ingredientsbuddy.parsing import ParsedIngredient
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
                                    "cheese", "lactose", "ghee", "yogurt", "buttermilk", "milkfat",
                                    "milk fat", "curd", "kefir", "paneer"), _fs("en:milk")),
    AllergenDef("eggs", "Eggs", _fs("egg", "albumin", "egg white", "egg yolk", "eggwhite"), _fs("en:eggs")),
    AllergenDef("fish", "Fish", _fs("fish", "salmon", "tuna", "cod", "anchovy", "tilapia", "pollock"),
                _fs("en:fish")),
    AllergenDef("shellfish", "Shellfish", _fs("shrimp", "crab", "lobster", "crayfish", "clam",
                                              "oyster", "mussel", "scallop", "shellfish", "prawn", "krill",
                                              "squid", "langoustine", "crustacean", "mollusc", "mollusk"),
                _fs("en:crustaceans", "en:molluscs")),
    AllergenDef("tree_nuts", "Tree nuts", _fs("almond", "cashew", "walnut", "pecan", "pistachio",
                                              "hazelnut", "macadamia", "brazil nut", "pine nut", "tree nut"),
                _fs("en:nuts")),
    AllergenDef("peanuts", "Peanuts", _fs("peanut", "groundnut"), _fs("en:peanuts")),
    AllergenDef("wheat", "Wheat", _fs("wheat", "durum", "semolina", "farina", "spelt", "whole wheat", "wholewheat"),
                _fs("en:wheat")),
    AllergenDef("soybeans", "Soybeans", _fs("soybeans", "soybean", "soya", "soy lecithin",
                                            "edamame", "tofu"), _fs("en:soybeans")),
    AllergenDef("sesame", "Sesame", _fs("sesame", "tahini"), _fs("en:sesame-seeds")),
    AllergenDef("gluten", "Gluten", _fs("wheat", "barley", "rye", "spelt", "triticale", "malt", "gluten"),
                _fs("en:gluten")),
    # Dextrose is usually corn-derived but is deliberately not a name-matched word: it only
    # counts when research lists corn among its source materials.
    AllergenDef("corn", "Corn", _fs("corn", "maize", "cornstarch", "corn syrup", "cornmeal", "cornflour",
                                    "corn flour", "corn masa", "masa"),
                # Defensive guess: Open Food Facts has no corn allergen tag.
                _fs("en:maize")),
]

# Oats are only ever a possible source of gluten (cross-contact), never a definite one.
# A bare "nut(s)" is ambiguous (peanut? tree nut?), so it is only a possible tree nut.
_POSSIBLE_ONLY: dict[str, frozenset[str]] = {"gluten": _fs("oat"), "tree_nuts": _fs("nut")}

_SYNONYMS = {"maize": "corn", "soy": "soybeans", "dairy": "milk"}

# Applied to the milk allergen ONLY. A plant "milk" or nut "butter" is not dairy, so the
# dairy word is dropped and the plant word kept ("almond milk" -> "almond"); other
# allergens always see the original text.
_NOT_DAIRY = re.compile(
    r"\b((?:almond|coconut|oat|soy|soya|rice|cashew|hazelnut|pea|hemp|flax) )milks?\b(?!\s+(?:chocolate|powder|solids|protein|fat|cream|cheese)\b)"
    r"|\b((?:cocoa|cacao|shea|almond|peanut|cashew|nut|seed|sunflower|coconut|apple) )butters?\b"
    r"|\bcream of tartar\b|\bcoconut cream\b|\bmilk thistle\b"  # milk thistle: a plant extract
)
# A may-contain clause runs to the next "." or ";", and never past a "contains" statement.
_MAY_CLAUSE = re.compile(r"may\s+(?:also\s+)?contain\b((?:(?!\bcontains\b)[^.;])*)")


def normalize_source(s: str) -> str:
    s = " ".join(s.lower().split())
    return _SYNONYMS.get(s, s)


ALLERGEN_LABELS = {a.key: a.label for a in ALLERGENS}


def allergen_key(word: str) -> str:
    """One allergen word as its key ("soy" -> "soybeans", "Tree Nuts" -> "tree_nuts").

    A word that maps to no key comes back normalized (lower case, single spaces), not dropped.
    """
    norm = normalize_source(word)
    key = norm.replace(" ", "_")
    return key if key in ALLERGEN_LABELS else norm


def allergen_label(key: str) -> str:
    """The display label of a key ("tree_nuts" -> "Tree nuts"); any other value is shown as stored."""
    return ALLERGEN_LABELS.get(key, key)


def _alternation(words: frozenset[str]) -> str:
    """Regex alternation of the words, tolerant of plurals: s, es and y -> ies."""
    alts = []
    for w in sorted(words, key=len, reverse=True):
        alts.append(re.escape(w) + "(?:s|es)?")
        if w.endswith("y"):
            alts.append(re.escape(w[:-1]) + "ies")
    return "|".join(alts)


def _pattern(words: frozenset[str]) -> re.Pattern[str]:
    """Word-boundary match of any of the words."""
    return re.compile(rf"\b(?:{_alternation(words)})\b")


def _definite_words(a: AllergenDef) -> frozenset[str]:
    # Include the raw synonyms (soy, maize, dairy) that normalize to this allergen's sources.
    extra = {raw for raw, norm in _SYNONYMS.items() if norm in a.sources or norm == a.key}
    return a.sources | frozenset(extra)


_DEFINITE = {a.key: _pattern(_definite_words(a)) for a in ALLERGENS}
_POSSIBLE = {k: _pattern(v) for k, v in _POSSIBLE_ONLY.items()}
_ANY_WORD = _alternation(
    frozenset().union(*(_definite_words(a) for a in ALLERGENS), *_POSSIBLE_ONLY.values())
)
_TERM_RE = re.compile(rf"(?:{_ANY_WORD})(?:\s+(?:{_ANY_WORD}))*")


def is_allergen_term(text: str) -> bool:
    """True when the text is only allergen words or synonyms ("tree nuts", "crustacean shellfish")."""
    return bool(_TERM_RE.fullmatch(" ".join(text.lower().split())))


def _hits(a: AllergenDef, text: str) -> tuple[bool, bool]:
    """(definite match, possible-only match) of an allergen's words in free text."""
    t = " ".join(text.lower().split())
    definite_text = t
    if a.key == "milk":
        definite_text = _NOT_DAIRY.sub(lambda m: (m.group(1) or m.group(2) or "").strip(), t)
    poss = _POSSIBLE.get(a.key)
    return bool(_DEFINITE[a.key].search(definite_text)), bool(poss and poss.search(t))


def allergen_words(text: str) -> dict[str, str]:
    """The allergen words in free text, as {key: the word found} ("soy lecithin" -> {"soybeans": "soy"}).

    Same matching as label text: plant milks and cocoa butter are not milk, and oats are a
    (possible) gluten word.
    """
    t = " ".join(text.lower().split())
    found: dict[str, str] = {}
    for a in ALLERGENS:
        definite_text = _NOT_DAIRY.sub(lambda m: (m.group(1) or m.group(2) or "").strip(), t) if a.key == "milk" else t
        poss = _POSSIBLE.get(a.key)
        m = _DEFINITE[a.key].search(definite_text) or (poss.search(t) if poss else None)
        if m:
            found[a.key] = m.group(0)
    return found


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
    """(contains, may_contain) for label text.

    A "may contain" marker covers only its own clause (up to the next "." or ";").
    """
    low = text.lower()
    clauses: list[str] = []

    def take(m: re.Match[str]) -> str:
        clauses.append(m.group(1))
        return " . "

    outside = _MAY_CLAUSE.sub(take, low)
    d_out, p_out = _hits(a, outside)
    in_hits = [_hits(a, c) for c in clauses]
    return d_out, p_out or any(d or p for d, p in in_hits)


def label_texts_of(items: list[ParsedIngredient]) -> list[str]:
    """Name and non-empty note of every node in the parsed tree, parents included."""
    out: list[str] = []
    for it in items:
        out.append(it.name)
        if it.note:
            out.append(it.note)
        out.extend(label_texts_of(list(it.sub)))
    return out


def _declared_hit(a: AllergenDef, term: str) -> bool:
    """A declared allergen term names this allergen: its exact key ("tree_nuts"), or one of its words
    ("wheat" also names gluten). A declared bare "nut(s)" is a definite claim, unlike free label text."""
    definite, possible = _hits(a, term)
    return term == a.key or definite or (a.key == "tree_nuts" and possible and term in ("nut", "nuts"))


def research_hits(
    name: str,
    sources: Sequence[str],
    definite: Sequence[str],
    possible: Sequence[str],
    unclear: bool,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(contains reasons, may-contain reasons) per allergen key from research data alone.

    Definite allergens are "contains" and possible ones "may contain", whatever source_unclear says.
    Source-material words are the backstop: definite when the source is clear, possible otherwise.
    """
    contains: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    may: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    source_terms = [normalize_source(s) for s in sources]
    for a in ALLERGENS:
        for term in source_terms:
            d, p = _hits(a, term)
            if d and not unclear:
                contains[a.key].append(f"{name}: source material {term}")
            elif d or p:
                may[a.key].append(f"{name}: possible source {term} (source unclear)")
        for term in map(normalize_source, definite):
            if _declared_hit(a, term):
                contains[a.key].append(f"{name}: declared allergen {term}")
            elif _hits(a, term)[1]:
                may[a.key].append(f"{name}: possible allergen {term}")
        for term in map(normalize_source, possible):
            if _declared_hit(a, term) or _hits(a, term)[1]:
                may[a.key].append(f"{name}: possible allergen {term}")
    return contains, may


def _source_keys(source: str) -> set[str]:
    """Allergen keys a source material points to, definitely or possibly."""
    term = normalize_source(source)
    return {a.key for a in ALLERGENS if any(_hits(a, term))}


def _possible_keys(term: str) -> set[str]:
    """Allergen keys a research `allergens_possible` entry names (as research_hits reads it)."""
    term = normalize_source(term)
    return {a.key for a in ALLERGENS if _declared_hit(a, term) or _hits(a, term)[1]}


def _kept_possible(possible: Sequence[str], sources: Sequence[str], stated: Sequence[str]) -> list[str]:
    """The possible allergens left once the label states some sources.

    An entry is dropped only when every allergen it names comes from an unstated source material
    and none from a stated one. An entry linked to no source material is kept.
    """
    stated_keys = set().union(*map(_source_keys, stated))
    unstated_keys = set().union(*(_source_keys(s) for s in sources if s not in stated))
    kept = []
    for term in possible:
        keys = _possible_keys(term)
        if not keys or keys & stated_keys or not keys <= unstated_keys:
            kept.append(term)
    return kept


def check_allergens(
    items: list[ResolvedItem],
    off_allergens: list[str],
    off_traces: list[str],
    label_texts: Sequence[str] = (),
) -> AllergenReport:
    contains: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    may: dict[str, list[str]] = {a.key: [] for a in ALLERGENS}
    unchecked: list[str] = []

    # sourcing imports this module, so its import waits until the call.
    from ingredientsbuddy.sourcing import stated_sources

    for it in items:
        name = it.parsed.name
        info = it.info
        stated = stated_sources(it.parsed, info)
        if stated:
            # The label names the source: only the stated sources count, and possible allergens
            # that came only from the unstated ones are dropped. Label text, statements, Open Food
            # Facts data and other ingredients still add their own flags below.
            multi = len(stated) > 1
            c_info, m_info = research_hits(
                name, stated, info.allergens,
                _kept_possible(info.allergens_possible, info.source_materials, stated), unclear=multi,
            )
            reason = f"{name}: source stated on label ({', '.join(stated)})"
            for a in ALLERGENS:
                hits = [_hits(a, normalize_source(s)) for s in stated]
                if any(d for d, _ in hits) and not multi:
                    c_info[a.key].append(reason)
                elif any(d or p for d, p in hits):
                    m_info[a.key].append(reason)
        else:
            unclear = info.source_unclear or it.parsed.unclear
            c_info, m_info = research_hits(
                name, info.source_materials, info.allergens, info.allergens_possible, unclear
            )
        for key in contains:
            contains[key] += c_info[key]
            may[key] += m_info[key]
        has_terms = bool(info.source_materials or info.allergens or info.allergens_possible)
        label_hit = False

        for a in ALLERGENS:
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

        no_info = not has_terms and not label_hit
        # An undisclosed source (natural flavors, spices) could hold any allergen, whatever partial
        # allergen lists research gave: it always keeps its "could contain any allergen" note.
        undisclosed = info.source_unclear and not info.source_materials
        if (
            info.status in ("pending_research", "unresolvable", "unchecked") or no_info or undisclosed
        ) and name not in unchecked:
            unchecked.append(name)

    for a in ALLERGENS:
        for text in label_texts:
            c, m = _label_states(a, text)
            if c:
                contains[a.key].append(f"label text: {text}")
            if m:
                may[a.key].append(f"label text: {text}")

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
