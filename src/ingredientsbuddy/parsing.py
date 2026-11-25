"""Ingredient-text normalization and parsing into weighted items."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

_PREFIX_RE = re.compile(r"^\s*ingredients\s*:\s*", re.IGNORECASE)
_PCT = r"\s*(?:%|percent)"
_NUM = r"(?<![\d.])(?:0?\.\d+|1(?:\.\d+)?|2(?:\.0+)?)"  # the US minor thresholds: up to 2%
_ANY_NUM = r"(?<![\d.])(?:\d+(?:\.\d+)?|\.\d+)"
_CONTAINS = r"\bcontains\s*:?\s*"
_MINOR_TAIL = r"(?:\s+of)?(?:\s+(?:each\s+of\s+)?the\s+following)?(?:\s+ingredients)?\s*:?\s*"
# A minor sub-list marker: "contains 2% or less of:", "less than 0.1% of",
# "contains one or more of the following:". Its items are ingredients, marked minor.
# Right after a segment-start "contains" any percentage counts ("Contains 3% or less of");
# elsewhere only the US thresholds up to 2% do, so "12% or less" mid-text is not a marker.
_MINOR_RE = re.compile(
    rf"^\s*{_CONTAINS}(?:less\s+than\s+{_ANY_NUM}{_PCT}|{_ANY_NUM}{_PCT}\s+or\s+less){_MINOR_TAIL}"
    rf"|(?:{_CONTAINS})?(?:less\s+than\s+{_NUM}{_PCT}|{_NUM}{_PCT}\s+or\s+less){_MINOR_TAIL}"
    rf"|{_CONTAINS}(?:one\s+or\s+more\s+of\s+)?(?:each\s+of\s+)?the\s+following"
    r"(?:\s+(?:ingredients|allergens))?\s*:?\s*",
    re.IGNORECASE,
)
# Allergen statements that follow the ingredient list ("Contains: milk, soy." /
# "May contain peanuts."). Removed from the list only when every item is an allergen word.
_STATEMENT_RE = re.compile(r"^(?:contains|may\s+(?:also\s+)?contain)\b\s*:?\s*")
_TRACES_RE = re.compile(r"^(?:traces?|trace\s+amounts|small\s+amounts)\s+of\s+")
_ITEM_SPLIT_RE = re.compile(r"\band/or\b|\band\b|\bor\b|&|/")
# A facility statement, anchored at the start of its sentence or clause ("Made in a facility
# that also processes tree nuts." / "Produced on shared equipment ..."). "Made with" never is.
_FACILITY_RE = re.compile(
    r"^(?:and\s+)?(?:(?:this\s+)?(?:product\s+)?(?:is|was)\s+)?(?:also\s+)?"
    r"(?:made|produced|processed|manufactured|packed|packaged)\s+(?:in|on|at)\s+"
    r"(?:(?:a|an|the)\s+)?(?:[\w'-]+\s+){0,3}?(?:facility|facilities|plants?|equipment|lines?)\b"
)
_MADE_WITH_RE = re.compile(r"^\s*made\s+with\b\s*:?\s*", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"\.(?=\s|$)")
# A period after a single letter or one of these is not a sentence end ("st. john's wort").
_ABBREVIATIONS = frozenset({"st", "u.s", "vit", "no", "approx"})
_TOKEN_RE = re.compile(r"[a-z.]+$", re.IGNORECASE)
_HEADER_MAX_WORDS = 4
_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_OPEN = "(["
_CLOSE = ")]"
MAX_INGREDIENT_NAME = 80
MAX_INGREDIENTS = 150
MAX_NESTING = 10  # deeper bracket groups are kept as a plain note
_NAME_FORBIDDEN = frozenset("<>{}[]`|\\=;")


@dataclass(frozen=True)
class ParsedIngredient:
    raw: str
    name: str
    position: int
    minor: bool
    sub: tuple[ParsedIngredient, ...] = ()
    unclear: bool = False
    note: str = ""


def normalize_name(raw: str) -> str:
    name = raw.lower().replace("&", " and ")
    name = _PERCENT_RE.sub(" ", name)
    for ch in "*†":
        name = name.replace(ch, "")
    name = " ".join(name.split()).strip(" .:;")
    for prefix in ("and ", "organic "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return " ".join(name.split())


def is_plausible_name(name: str) -> bool:
    """False for text that cannot be an ingredient name: too long, no letters, or markup-like.

    A denylist: control characters, angle brackets, braces, square brackets, backtick, pipe,
    backslash, equals and semicolon are rejected; everything else
    (trademark signs, quotes, dashes, "#", "+", ":") is allowed, because real US labels use
    them. Run on a normalized name. When in doubt this allows: a false reject drops an
    ingredient from scoring.
    """
    if not name or len(name) > MAX_INGREDIENT_NAME or not any(ch.isalpha() for ch in name):
        return False
    return not any(ch in _NAME_FORBIDDEN or ord(ch) < 32 or ord(ch) == 127 for ch in name)


def _split_top_level(text: str, separators: str) -> list[str]:
    """Split on separators at bracket depth 0. Stray closers are ignored;
    unbalanced openers simply run to the end of the string."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0 and ch in separators:
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return parts


def _split_brackets(segment: str) -> tuple[str, list[str]]:
    """Return (text outside brackets, content of each top-level bracket group)."""
    outside: list[str] = []
    groups: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in segment:
        if ch in _OPEN:
            if depth > 0:
                current.append(ch)
            depth += 1
        elif ch in _CLOSE:
            if depth == 0:
                continue  # stray closer
            depth -= 1
            if depth == 0:
                groups.append("".join(current))
                current = []
            else:
                current.append(ch)
        elif depth > 0:
            current.append(ch)
        else:
            outside.append(ch)
    if depth > 0:  # unbalanced: close at end of string
        groups.append("".join(current))
    return "".join(outside), groups


def _depth_at(text: str, index: int) -> int:
    depth = 0
    for ch in text[:index]:
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
    return depth


def _is_list(content: str) -> bool:
    """A parenthetical is a sub-list only with a top-level comma/semicolon or colon."""
    return len(_split_top_level(content, ",;")) > 1 or ":" in _split_brackets(content)[0]


def _first_top_level(text: str, chars: str) -> int:
    depth = 0
    for i, ch in enumerate(text):
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0 and ch in chars:
            return i
    return -1


def _merge_notes(*notes: str) -> str:
    return "; ".join(n for n in notes if n)


def _parse_group_list(
    content: str,
    count: list[int],
    depth: int,
    minor: bool = False,
    offset: int = 0,
    header_words: int | None = None,
) -> tuple[ParsedIngredient, ...]:
    """Parse a list; a leading "header:" is merged into each sub's own note.

    `header_words` caps the header's length (top-level component labels like "Crust:").
    """
    colon = _first_top_level(content, ":")
    comma = _first_top_level(content, ",;")
    if colon >= 0 and (comma < 0 or colon < comma) and not _find_marker(content):
        header = normalize_name(content[:colon])
        if header_words is None or len(header.split()) <= header_words:
            subs = _parse_list(content[colon + 1:], count, depth, False, offset)
            if header:
                subs = [replace(s, note=_merge_notes(header, s.note)) for s in subs]
            return tuple(subs)
    return tuple(_parse_list(content, count, depth, minor, offset))


def _parse_item(
    segment: str, position: int, minor: bool, count: list[int], depth: int
) -> ParsedIngredient | None:
    outside, groups = _split_brackets(segment)
    name = normalize_name(outside)
    if not name:
        return None
    sub: tuple[ParsedIngredient, ...] = ()
    notes: list[str] = []
    for content in groups:
        if depth < MAX_NESTING and _is_list(content):
            sub += _parse_group_list(content, count, depth + 1)
        else:
            note = normalize_name(content)
            if note:
                notes.append(note)
    note = "; ".join(notes)
    return ParsedIngredient(
        raw=segment.strip(),
        name=name,
        position=position,
        minor=minor,
        sub=sub,
        unclear="and/or" in name or "and/or" in note or any(s.unclear for s in sub),
        note=note,
    )


def _find_marker(segment: str) -> re.Match[str] | None:
    """First minor marker at bracket depth 0 (it may sit mid-segment after a period)."""
    match = _MINOR_RE.search(segment)
    while match and _depth_at(segment, match.start()) > 0:
        match = _MINOR_RE.search(segment, match.end())
    return match


def _parse_list(
    text: str, count: list[int], depth: int, minor: bool = False, offset: int = 0
) -> list[ParsedIngredient]:
    """`count` = [items parsed so far, truncated flag, limit]; stops at the limit."""
    items: list[ParsedIngredient] = []
    for segment in _split_top_level(text, ",;"):
        match = _find_marker(segment)
        if match:
            pieces = [(segment[: match.start()], minor), (segment[match.end():], True)]
            minor = True
        else:
            pieces = [(segment, minor)]
        for piece, is_minor in pieces:
            if count[0] >= count[2]:
                if normalize_name(piece):
                    count[1] = 1
                continue
            item = _parse_item(piece, offset + len(items), is_minor, count, depth)
            if item is not None:
                items.append(item)
                count[0] += 1
    return items


def _is_abbreviation_end(text: str, index: int) -> bool:
    token = _TOKEN_RE.search(text, 0, index)
    word = token.group().lstrip(".").lower() if token else ""
    return len(word) == 1 or word in _ABBREVIATIONS


def _sentences(text: str) -> list[str]:
    """Split on a period followed by whitespace (or the end), at bracket depth 0 only,
    and never after a single letter or a known abbreviation."""
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_RE.finditer(text):
        if _depth_at(text, m.start()) == 0 and not _is_abbreviation_end(text, m.start()):
            parts.append(text[start:m.start()])
            start = m.end()
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _is_allergen_list(text: str, depth: int = 0, classes_only: bool = False) -> bool:
    """True when every comma / "and" / "or" item (and bracketed sub-item) is an allergen word.

    `classes_only` accepts only the allergen names themselves ("milk", "tree nuts"), not
    ingredients that carry one ("whey", "soy lecithin").
    """
    from ingredientsbuddy.allergens import is_allergen_class, is_allergen_term  # allergens imports us

    is_term = is_allergen_class if classes_only else is_allergen_term
    if depth > MAX_NESTING:
        return False
    found = False
    for segment in _split_top_level(text, ",;"):
        outside, groups = _split_brackets(segment)
        words = [w.strip(" .:") for w in _ITEM_SPLIT_RE.split(outside)]
        words = [w for w in words if w]
        if groups and not words:
            return False
        if not all(is_term(w) for w in words):
            return False
        if not all(_is_allergen_list(g, depth + 1, classes_only) for g in groups):
            return False
        found = found or bool(words)
    return found


def _statement(sentence: str) -> str | None:
    """The "Contains ..." / "May contain ..." statement this text makes; None for ingredient text.

    Ruling R31: it is a statement only when every item after it is an allergen word; a minor
    marker ("contains 2% or less of") is an ingredient sub-list. Facility clauses are handled
    by _split_facility. When in doubt the text stays ingredients; all label text is scanned
    for allergens anyway.
    """
    low = " ".join(sentence.lower().split())
    if _MINOR_RE.match(low):
        return None
    m = _STATEMENT_RE.match(low)
    if m:
        rest = low[m.end():]
        if low.startswith("may"):
            rest = _TRACES_RE.sub("", rest, count=1)
        return low if _is_allergen_list(rest) else None
    return None


def _split_facility(sentence: str) -> tuple[str, str, str]:
    """(ingredient text before, facility clause, text after) of a sentence.

    The clause starts at a segment matching _FACILITY_RE and takes only the following
    segments that are bare allergen names ("..., tree nuts and milk"); it stops at the first
    other segment, which starts the text after. No clause: (sentence, "", "").
    """
    parts = _split_top_level(sentence, ",;")
    starts = []
    offset = 0
    for part in parts:
        starts.append(offset)
        offset += len(part) + 1
    for i, part in enumerate(parts):
        if _FACILITY_RE.match(" ".join(part.lower().split())):
            j = i + 1
            while j < len(parts) and _is_allergen_list(parts[j], classes_only=True):
                j += 1
            before = sentence[: max(starts[i] - 1, 0)]
            if j == len(parts):
                return before, sentence[starts[i]:], ""
            return before, sentence[starts[i]: starts[j] - 1], sentence[starts[j]:]
    return sentence, "", ""


def _split_statements(text: str) -> tuple[list[str], list[str]]:
    """(ingredient sentences, allergen statements) of the label text.

    A facility clause splits its sentence; the text after the clause is classified again
    (a statement, another facility clause, or ingredient text).
    """
    text = _PREFIX_RE.sub("", text, count=1)
    sentences: list[str] = []
    statements: list[str] = []
    for sentence in _sentences(text):
        pending = _MADE_WITH_RE.sub("", sentence, count=1)
        while pending.strip():
            statement = _statement(pending)
            if statement is not None:
                statements.append(statement)
                break
            before, clause, pending = _split_facility(pending)
            if before.strip():
                sentences.append(before)
            if clause.strip():
                statements.append(f"may contain: {' '.join(clause.lower().split())}")
    return sentences, statements


def allergen_statements(text: str) -> list[str]:
    """The "Contains ..." / "May contain ..." statements removed from the ingredient list."""
    return _split_statements(text or "")[1]


def parse_ingredients(
    text: str, limit: int = MAX_INGREDIENTS
) -> tuple[list[ParsedIngredient], bool]:
    """(items, truncated). Keeps at most `limit` items; truncated says some were dropped.

    Allergen statements are not ingredients: they are left out here (see allergen_statements).
    A sentence starting with a short "Component:" header ("Crust: ...") notes each item with it.
    """
    if not text or not text.strip():
        return [], False
    count = [0, 0, limit]
    items: list[ParsedIngredient] = []
    minor = False
    for sentence in _split_statements(text)[0]:
        parsed = _parse_group_list(sentence, count, 0, minor, len(items), _HEADER_MAX_WORDS)
        if parsed:
            minor = parsed[-1].minor
        items.extend(parsed)
    return items, bool(count[1])


def split_ingredients(text: str) -> list[ParsedIngredient]:
    return parse_ingredients(text)[0]
