"""Ingredient-text normalization and parsing into weighted items."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

_PREFIX_RE = re.compile(r"^\s*ingredients\s*:\s*", re.IGNORECASE)
_MINOR_RE = re.compile(
    r"(?:contains\s+)?(?:less\s+than\s+2\s*%|(?<![\d.])2\s*%\s+or\s+less)(?:\s+of)?\s*:?\s*",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_OPEN = "(["
_CLOSE = ")]"
_MINOR_WEIGHT = 0.25
MAX_INGREDIENT_NAME = 80
MAX_INGREDIENTS = 150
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
    if name.startswith("organic "):
        name = name[len("organic "):]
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


def _parse_group_list(content: str, count: list[int]) -> tuple[ParsedIngredient, ...]:
    """Parse a bracketed list; a leading "header:" becomes each sub's note."""
    colon = _first_top_level(content, ":")
    comma = _first_top_level(content, ",;")
    if colon >= 0 and (comma < 0 or colon < comma) and not _find_marker(content):
        header = normalize_name(content[:colon])
        subs = _parse_list(content[colon + 1:], count)
        if header:
            subs = [replace(s, note=header) for s in subs]
        return tuple(subs)
    return tuple(_parse_list(content, count))


def _parse_item(
    segment: str, position: int, minor: bool, count: list[int]
) -> ParsedIngredient | None:
    outside, groups = _split_brackets(segment)
    name = normalize_name(outside)
    if not name:
        return None
    sub: tuple[ParsedIngredient, ...] = ()
    notes: list[str] = []
    for content in groups:
        if _is_list(content):
            sub += _parse_group_list(content, count)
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


def _parse_list(text: str, count: list[int]) -> list[ParsedIngredient]:
    """`count` = [items parsed so far, truncated flag, limit]; stops at the limit."""
    items: list[ParsedIngredient] = []
    minor = False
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
            item = _parse_item(piece, len(items), is_minor, count)
            if item is not None:
                items.append(item)
                count[0] += 1
    return items


def parse_ingredients(
    text: str, limit: int = MAX_INGREDIENTS
) -> tuple[list[ParsedIngredient], bool]:
    """(items, truncated). Keeps at most `limit` items; truncated says some were dropped."""
    if not text or not text.strip():
        return [], False
    count = [0, 0, limit]
    items = _parse_list(_PREFIX_RE.sub("", text, count=1), count)
    return items, bool(count[1])


def split_ingredients(text: str) -> list[ParsedIngredient]:
    return parse_ingredients(text)[0]


def leaf_weights(items: list[ParsedIngredient]) -> list[tuple[ParsedIngredient, float]]:
    def spread(item: ParsedIngredient, weight: float) -> list[tuple[ParsedIngredient, float]]:
        if not item.sub:
            return [(item, weight)]
        share = weight / len(item.sub)
        return [pair for s in item.sub for pair in spread(s, share)]

    result: list[tuple[ParsedIngredient, float]] = []
    for item in items:
        weight = 1.0 / (item.position + 1)
        if item.minor:
            weight *= _MINOR_WEIGHT
        result.extend(spread(item, weight))
    return result
