"""Which source material a label states for an ingredient ("maltodextrin (corn)").

Fails safe: any doubt about what the label says means no match.
"""

from __future__ import annotations

import re

from ingredientsbuddy.allergens import is_allergen_term, normalize_source
from ingredientsbuddy.parsing import ParsedIngredient
from ingredientsbuddy.types import IngredientInfo

_INELIGIBLE_STATUSES = frozenset({"pending_research", "unresolvable", "unchecked"})
_TOKEN_SPLIT_RE = re.compile(r"\band/or\b|\band\b|\bor\b|,|/")
# Words that make a note something other than a plain source name ("wheat free", "not from corn").
_NOT_A_SOURCE = frozenset({
    "no", "not", "non", "free", "without", "less", "contains", "contain", "from", "for", "with",
})


def is_eligible(info: IngredientInfo) -> bool:
    """True when the label's stated source can narrow this ingredient: an unclear source among 2+."""
    return (
        info.source_unclear
        and len(info.source_materials) >= 2
        and info.status not in _INELIGIBLE_STATUSES
    )


def _forms(word: str) -> set[str]:
    """A normalized word and its simple plural/singular forms ("soybean" <-> "soybeans")."""
    forms = {word, word + "s", word + "es"}
    if word.endswith("es"):
        forms.add(word[:-2])
    if word.endswith("s"):
        forms.add(word[:-1])
    return forms


def _same_source(token: str, material: str) -> bool:
    t, m = normalize_source(token), normalize_source(material)
    return t in _forms(m) or m in _forms(t)


def stated_sources(parsed: ParsedIngredient, info: IngredientInfo) -> tuple[str, ...]:
    """The ingredient's source materials (KB spelling and order) named by the item's own note.

    Every part of the note must be only source words of this ingredient and the connectors
    ",", "and", "or", "and/or", "/". Anything else anywhere in it gives ().
    """
    if not is_eligible(info) or not parsed.own_note:
        return ()
    named: set[str] = set()
    for part in parsed.own_note.split("; "):
        tokens = [t.strip() for t in _TOKEN_SPLIT_RE.split(part)]
        tokens = [t for t in tokens if t]
        if not tokens:
            return ()
        for token in tokens:
            matches = [m for m in info.source_materials if _same_source(token, m)]
            if not matches:
                return ()
            named.update(matches)
    return tuple(m for m in info.source_materials if m in named)


def unlisted_source(parsed: ParsedIngredient, info: IngredientInfo) -> str | None:
    """The normalized note when it looks like a source the knowledge base doesn't list.

    For an eligible ingredient whose own note did not match: a plain allergen word, or a 1-2
    word alphabetic phrase with no negation or other non-source word ("rice"). For an admin list.
    """
    note = parsed.own_note
    if not note or not is_eligible(info) or stated_sources(parsed, info):
        return None
    norm = normalize_source(note)
    if is_allergen_term(norm):
        return norm
    words = norm.split()
    if 1 <= len(words) <= 2 and all(w.isalpha() and w not in _NOT_A_SOURCE for w in words):
        return norm
    return None
