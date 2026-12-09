"""Origins: the points of a product page's "Where this comes from" section, each with its rating.

Computed when the page renders, from the product's web origin claims (`origin_checks`), its Open
Food Facts place columns and the typical growing regions of its ingredients' crops. Not stored:
nothing here changes the result, score, allergens or knowledge base. The rating is derived, never stored, and only `rating_for` decides it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any, Literal
from urllib.parse import urlsplit

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ingredientsbuddy import growing, mapdraw, origin_checks, places, source_checks
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.mapdraw import MapView
from ingredientsbuddy.models import Ingredient, Product, ProductOriginClaim
from ingredientsbuddy.origin_check import ADDRESS_RE
from ingredientsbuddy.places import Place
from ingredientsbuddy.scan import ScanResult
from ingredientsbuddy.source_checks import SourceLine
from ingredientsbuddy.types import ResolvedItem

Rating = Literal["confirmed", "most_likely", "expected", "generic"]
Evidence = Literal["off", "web", "growing"]

RATING_LABELS: dict[Rating, str] = {
    "confirmed": "Confirmed source",
    "most_likely": "Most likely",
    "expected": "Expected",
    "generic": "Generic",
}
RATING_HELP: dict[Rating, str] = {
    "confirmed": "The label or the maker states the place for this product, and we have reviewed it.",
    "most_likely": "The place is stated for this product, but we haven't verified it.",
    "expected": "Nobody states it; inferred from what we know about this product.",
    "generic": "Where the crop is typically grown; says nothing about this product.",
}

NOT_RESEARCHED = frozenset({"pending_research", "unresolvable", "unchecked"})
MIN_UNMATCHED = 3  # a shorter leftover ("ca" from "Toronto, CA") says nothing on its own
MAX_GENERIC_INGREDIENTS = 5


def rating_for(evidence: Evidence, status: str | None = None) -> Rating:
    """The one rule for a point's rating. "expected" is never produced in this version."""
    if evidence == "web" and status == "reviewed":
        return "confirmed"
    if (evidence == "web" and status == "unreviewed") or evidence == "off":
        return "most_likely"
    if evidence == "growing":
        return "generic"
    raise ValueError(f"no rating for evidence {evidence!r} with status {status!r}")


@dataclass(frozen=True)
class OriginPoint:
    number: int | None  # None: not on the map
    subject: str  # "Made in", "Ingredients from", or for generic points "Corn (maltodextrin)"
    place_name: str
    place: Place | None
    rating: Rating
    evidence: Evidence
    quote: str | None = None
    url: str | None = None
    title: str | None = None
    on: date | None = None


@dataclass(frozen=True)
class OriginSection:
    stated: tuple[OriginPoint, ...]
    generic: tuple[OriginPoint, ...]
    maps: tuple[MapView, ...]
    checked_none_on: date | None = None  # the day the web check found nothing (or all was rejected)
    can_check: bool = False  # origin checks are on and one can be started for this product
    check_running_id: int | None = None  # a running origin check of this product


def known_crop(item: ResolvedItem, line: SourceLine | None) -> str | None:
    """The ingredient's one source crop when we know it: the only source material of a researched
    ingredient, the one source its label states, or the one source a reviewed web check names."""
    if line is not None and len(line.sources) == 1:
        if line.state == "label" or (line.state == "web" and line.reviewed):
            return line.sources[0]
    info = item.info
    if info.status not in NOT_RESEARCHED and len(info.source_materials) == 1:
        return info.source_materials[0]
    return None


def _is_address(texts: list[str]) -> bool:
    """Whether a place field gives a maker's, seller's or importer's address ("Distributed by Acme,
    Chicago, Illinois"): any entry, or the entries re-joined (Open Food Facts splits on commas)."""
    return any(ADDRESS_RE.search(places.clean(t)) for t in [*texts, ", ".join(texts)])


def _field_points(subject: str, texts: list[str] | None) -> list[OriginPoint]:
    """One Open Food Facts place field's points; none at all when the field reads as an address."""
    if not texts or _is_address(texts):
        return []
    resolved = places.resolve(texts)
    rating = rating_for("off")
    return [
        *(OriginPoint(None, subject, p.name, p, rating, "off") for p in resolved.places),
        *(OriginPoint(None, subject, t, None, rating, "off") for t in resolved.unmatched if len(t) >= MIN_UNMATCHED),
    ]


def is_web_url(url: Any) -> bool:
    """Only http(s) links are rendered as links; a url that doesn't parse ("http://[bad") is none."""
    try:
        return isinstance(url, str) and urlsplit(url).scheme in ("http", "https")
    except ValueError:
        return False


def web_points(claims: list[ProductOriginClaim]) -> list[OriginPoint]:
    """One point per shown web claim, in stored order: subject the ingredient's label name, or "Made
    in" for the product. A claim without both a quote and an http(s) link is no finding and is
    dropped. A place_key that resolves puts the point on the map; otherwise it is listed only."""
    out: list[OriginPoint] = []
    for c in claims:
        if not c.quote or not is_web_url(c.url):
            continue
        place = places.get(c.place_key) if c.place_key else None
        on = c.reviewed_at if c.status == "reviewed" and c.reviewed_at else c.created_at
        out.append(OriginPoint(
            None, c.label_name or "Made in", place.name if place else c.place_text, place,
            rating_for("web", c.status), "web", c.quote, c.url, c.title, on.date() if on else None,
        ))
    return out


def off_points(product: Product) -> list[OriginPoint]:
    """The product's Open Food Facts places: "Made in" first, then "Ingredients from"; in each, one
    point per gazetteer place, then one per showable unmatched text (never on the map). Unnumbered.
    A field that reads as an address (`origin_check.ADDRESS_RE`) gives no points."""
    return [
        *_field_points("Made in", product.manufacturing_places),
        *_field_points("Ingredients from", product.origins),
    ]


def generic_points(result: ScanResult, lines: Mapping[int, SourceLine]) -> list[OriginPoint]:
    """Typical growing regions for the first five ingredients (label order) whose one crop is known
    and in the table, each crop once; one unnumbered point per place of its entry."""
    used: list[growing.GrowingEntry] = []
    out: list[OriginPoint] = []
    rating = rating_for("growing")
    for item in result.items:
        if len(used) == MAX_GENERIC_INGREDIENTS:
            break
        crop = known_crop(item, lines.get(item.info.id))
        entry = growing.entry_for(crop) if crop else None
        if entry is None or entry in used:
            continue
        used.append(entry)
        crop_name = f"{entry.crop[:1].upper()}{entry.crop[1:]}"
        same = item.parsed.name.strip().lower() == entry.crop.lower()
        subject = crop_name if same else f"{crop_name} ({item.parsed.name})"
        out.extend(OriginPoint(None, subject, p.name, p, rating, "growing") for p in entry.places)
    return out


def product_origins(
    session: Session, product: Product, result: ScanResult | None, now: datetime,
    lines: Mapping[int, SourceLine] | None = None,
) -> OriginSection:
    """The section for one product page. Numbers run 1.. over the stated points that have a place,
    then on over the generic points; the maps carry the numbered points. `lines` are the result's
    source lines when the caller already has them (`source_checks.source_lines`). Web points come
    before the Open Food Facts points."""
    settings = get_settings()
    checks_on = settings.origin_checks_per_day > 0
    stated = [*web_points(origin_checks.shown_claims(session, product.barcode)), *off_points(product)]
    if result is None:
        lines = {}
    elif lines is None:
        lines = source_checks.source_lines(session, product, result, now)
    generic = generic_points(result, lines) if result is not None else []
    numbered: list[OriginPoint] = []
    count = 0
    for point in [*stated, *generic]:
        if point.place is not None:
            count += 1
            point = replace(point, number=count)
        numbered.append(point)
    maps = mapdraw.views([(p.number, p.place, p.rating) for p in numbered if p.number is not None and p.place])
    check_state = origin_checks.state(session, product, now, settings.origin_check_reuse_days)
    checked_none_on = None
    if check_state in ("checked_none", "closed"):
        check = origin_checks.latest_check(session, product.barcode)
        checked_none_on = (check.finished_at or check.created_at).date() if check is not None else None
    running = None
    if checks_on and check_state == "running":  # its page answers 404 while checks are off
        running = origin_checks.running_check(session, product.barcode)
    return OriginSection(
        tuple(numbered[: len(stated)]), tuple(numbered[len(stated):]), maps,
        checked_none_on=checked_none_on,
        # A check needs the stored result (what it asks about comes from there).
        can_check=checks_on and check_state == "open" and bool(product.result),
        check_running_id=running.id if running is not None else None,
    )


@dataclass(frozen=True)
class TopCrop:
    """One crop on the explainer page: its growing entry, the most-seen ingredients made from it
    (canonical names, most-seen first) and a world map of its places, numbered 1.. in entry order."""

    entry: growing.GrowingEntry
    ingredients: tuple[str, ...]
    view: MapView


def top_crops(session: Session, limit: int = 10) -> list[TopCrop]:
    """The crops of the `limit` most-seen ingredients that have exactly one source material with a
    growing entry (ties by name); pending ones are left out. Ingredients sharing a crop are grouped
    under it, in the position of the most-seen one. Every marker is generic."""
    rows = session.execute(
        select(Ingredient.canonical_name, Ingredient.source_materials)
        .where(Ingredient.status.in_(("ai", "reviewed")), func.cardinality(Ingredient.source_materials) == 1)
        .order_by(Ingredient.times_seen.desc(), Ingredient.canonical_name)
    )
    grouped: dict[str, tuple[growing.GrowingEntry, list[str]]] = {}
    counted = 0
    for name, sources in rows:
        if counted == limit:
            break
        entry = growing.entry_for(sources[0] or "")
        if entry is None:
            continue
        grouped.setdefault(entry.crop, (entry, []))[1].append(name)
        counted += 1
    rating = rating_for("growing")
    return [
        TopCrop(entry, tuple(names), mapdraw.views([(i, p, rating) for i, p in enumerate(entry.places, 1)])[0])
        for entry, names in grouped.values()
    ]
