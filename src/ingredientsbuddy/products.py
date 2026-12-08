import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Literal

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import get_settings
from ingredientsbuddy import tracing
from ingredientsbuddy.fdc import FdcClient, FdcLookup
from ingredientsbuddy.nobarcode import is_nb_id
from ingredientsbuddy.models import Product, WantedBarcode
from ingredientsbuddy.submissions import supersede_pending
from ingredientsbuddy.off import OffClient, OffProduct, OffUnavailable, normalize_barcode

Status = Literal["cached", "fetched", "refreshed", "not_found", "no_ingredients"]
RECHECK_AFTER = timedelta(days=7)
log = logging.getLogger(__name__)


@dataclass
class ProductLookup:
    product: Product | None
    status: Status


def _note_wanted(session: Session, barcode: str, reason: str, now: datetime) -> None:
    stmt = insert(WantedBarcode).values(
        barcode=barcode, reason=reason, first_seen=now, last_seen=now, times_requested=1
    )
    session.execute(
        stmt.on_conflict_do_update(
            index_elements=[WantedBarcode.barcode],
            set_={
                "reason": reason,
                "last_seen": now,
                "times_requested": WantedBarcode.times_requested + 1,
            },
        )
    )


def _outcome(found: OffProduct | None) -> str:
    if found is None:
        return "not found"
    return "found" if found.ingredients_text else "no ingredients"


@tracing.step(
    "Open Food Facts lookup",
    inputs=lambda off, candidates: {"barcodes": candidates},
    outputs=lambda found: {"result": _outcome(found)},
)
def _fetch_any(off: OffClient, candidates: list[str]) -> OffProduct | None:
    for candidate in candidates:
        found = off.fetch(candidate)
        if found is not None:
            return found
    return None


@tracing.step(
    "USDA lookup",
    inputs=lambda fdc, barcode: {"barcode": barcode},
    outputs=lambda r: {"result": "failed" if r.failed else _outcome(r.product)},
)
def _usda_lookup(fdc: FdcClient, barcode: str) -> FdcLookup:
    return fdc.lookup(barcode)


def _merge(found: OffProduct, usda: OffProduct) -> OffProduct:
    """OFF's record with its missing ingredient list filled from USDA; OFF wins everywhere else.

    USDA's nutrition replaces OFF's only when USDA has some (its panel belongs with its
    ingredient list); OFF's serving size and categories are kept when present.
    """
    return replace(
        found,
        ingredients_text=usda.ingredients_text,
        nutriments=usda.nutriments or found.nutriments,
        serving_quantity=(
            found.serving_quantity if found.serving_quantity is not None else usda.serving_quantity
        ),
        categories=found.categories or usda.categories,
        source="off+usda",
    )


def _as_off_product(product: Product) -> OffProduct:
    """A stored product as the record _merge takes."""
    return OffProduct(
        barcode=product.barcode,
        name=product.name,
        brand=product.brand,
        categories=list(product.off_categories or []),
        ingredients_text=product.ingredients_text,
        nutriments=dict(product.nutriments or {}),
        serving_quantity=None if product.serving_quantity is None else float(product.serving_quantity),
        allergens=list(product.allergens_tags or []),
        traces=list(product.traces_tags or []),
        nova_group=product.nova_group,
        product_type=product.product_type,
        image_url=product.image_url,
        origins=list(product.origins or []),
        manufacturing_places=list(product.manufacturing_places or []),
        source=product.source,
    )


def _lookup(
    off: OffClient, fdc: FdcClient | None, candidates: list[str], stopgap: bool = True
) -> tuple[OffProduct | None, bool, bool]:
    """OFF first; USDA only fills a product OFF lacks, or OFF's missing ingredient list.

    Returns the record, whether USDA failed (so "USDA has nothing" and "USDA couldn't be
    asked" can be told apart) and whether OFF was down (the record is then a USDA stopgap).
    USDA is asked once: FdcClient.lookup already tries every padding of the barcode. When OFF is down and `stopgap` is on, a USDA record with ingredients is
    returned instead (its source is "usda"); otherwise OffUnavailable propagates, so a barcode
    is never recorded as "not found" while OFF can't be asked.
    """
    try:
        found = _fetch_any(off, candidates)
    except OffUnavailable:
        if fdc is None or not stopgap:
            raise
        usda = _usda_lookup(fdc, candidates[0]).product
        if usda is None or not usda.ingredients_text:
            raise
        tracing.note(off_unavailable=True, usda_stopgap=True)
        return replace(usda, barcode=candidates[-1]), False, True
    if fdc is None or (found is not None and found.ingredients_text):
        return found, False, False
    result = _usda_lookup(fdc, candidates[0])
    usda = result.product
    if usda is None or not usda.ingredients_text:
        return found, result.failed, False
    if found is None:
        # Stored as EAN-13 for a UPC-A scan (the last candidate), like OFF's records.
        return replace(usda, barcode=candidates[-1]), False, False
    return _merge(found, usda), False, False


def _apply(product: Product, off_product: OffProduct, now: datetime) -> None:
    # Place lists are not in `changed`: where a product comes from never clears its result.
    changed = (
        product.ingredients_text != off_product.ingredients_text
        or product.nutriments != off_product.nutriments
        or product.image_url != off_product.image_url
        or product.source != off_product.source
    )
    product.name = off_product.name
    product.brand = off_product.brand
    product.off_categories = off_product.categories
    product.ingredients_text = off_product.ingredients_text
    product.nutriments = off_product.nutriments
    product.serving_quantity = (
        None if off_product.serving_quantity is None else Decimal(str(off_product.serving_quantity))
    )
    product.allergens_tags = off_product.allergens
    product.traces_tags = off_product.traces
    product.nova_group = off_product.nova_group
    product.product_type = off_product.product_type
    product.image_url = off_product.image_url
    product.origins = off_product.origins
    product.manufacturing_places = off_product.manufacturing_places
    product.source = off_product.source
    product.fetched_at = now
    if changed:
        product.result = None
        product.rules_version = None


def _stamp(product: Product, now: datetime, scanned: bool) -> None:
    """Recent scans orders by last_scanned_at: a scan moves a product up, a mere page view does not.
    A product nobody has scanned yet is always stamped."""
    if scanned or product.last_scanned_at is None:
        product.last_scanned_at = now


def mark_scanned(session: Session, code: str, now: datetime) -> None:
    """A scan (camera or typed number) of a product we already have: move it up Recent scans."""
    try:
        candidates = normalize_barcode(code)
    except ValueError:
        return
    session.execute(update(Product).where(Product.barcode.in_(candidates)).values(last_scanned_at=now))
    session.commit()


def get_product(
    session: Session,
    off: OffClient,
    code: str,
    now: datetime,
    fdc: FdcClient | None = None,
    *,
    scanned: bool = True,
) -> ProductLookup:
    """Look the product up, from our database when we can. `scanned=False` is a page view (a link,
    a crawler, a bookmark): it shows the product without moving it up Recent scans."""
    candidates = normalize_barcode(code)
    cached = session.scalars(select(Product).where(Product.barcode.in_(candidates))).first()
    if is_nb_id(code):  # no barcode: only ever in our database, never looked up outside
        if cached is None:
            return ProductLookup(None, "not_found")
        _stamp(cached, now, scanned)
        session.commit()
        return ProductLookup(cached, "cached")
    status: Status

    if cached is not None:
        stale = now - cached.fetched_at > timedelta(days=get_settings().refresh_days)
        try:
            # A stored list beats a USDA stopgap, so the stopgap is only for rows without one.
            fresh, fdc_failed, _ = (
                _lookup(off, fdc, [cached.barcode], stopgap=not cached.ingredients_text)
                if stale
                else (None, False, False)
            )
        except OffUnavailable:
            if not cached.ingredients_text:
                raise
            # OFF is down: show what we stored, not restamped, so the next scan asks OFF again.
            tracing.note(off_unavailable=True, served_stored=True)
            _stamp(cached, now, scanned)
            session.commit()
            return ProductLookup(cached, "cached")
        if "user" in cached.source and not (fresh and fresh.ingredients_text):
            # A shopper's label submission: kept until OFF or USDA have the ingredients.
            fresh = None
        elif fdc_failed and "usda" in cached.source and not (fresh and fresh.ingredients_text):
            # USDA couldn't be asked: keep its data and refresh on a later scan (no restamp).
            fresh, stale = None, False
        elif not stale and not cached.ingredients_text and fdc is not None:
            # Stored without ingredients (e.g. before USDA was on): USDA may have them now.
            # FdcClient remembers misses, so a popular product costs few requests.
            usda = _usda_lookup(fdc, cached.barcode).product
            if usda is not None and usda.ingredients_text:
                fresh = _merge(_as_off_product(cached), usda)
        if fresh is None:
            # Fresh enough, or OFF no longer lists it: keep what we have, and restamp
            # so we do not ask OFF again on every scan.
            if stale:
                cached.fetched_at = now
            _stamp(cached, now, scanned)
            if cached.ingredients_text:
                session.commit()
                return ProductLookup(cached, "cached")
            _note_wanted(session, cached.barcode, "no_ingredients", now)
            session.commit()
            return ProductLookup(cached, "no_ingredients")
        product = cached
        if "user" in product.source:
            supersede_pending(session, product.barcode)
        _apply(product, fresh, now)
        status = "refreshed"
    else:
        fresh, _, off_was_down = _lookup(off, fdc, candidates)
        if fresh is None:
            _note_wanted(session, candidates[0], "not_found", now)
            session.commit()
            return ProductLookup(None, "not_found")
        # Two first scans of one new barcode can race here: insert the bare row with ON CONFLICT DO
        # NOTHING (the second waits for the first, then skips) and fill whichever row is there.
        session.execute(
            insert(Product).values(barcode=fresh.barcode, fetched_at=now).on_conflict_do_nothing()
        )
        product = session.get(Product, fresh.barcode, populate_existing=True)
        assert product is not None
        _apply(product, fresh, now)
        if off_was_down:
            # A USDA stopgap while OFF was down: ask OFF again after a day, not after 90.
            product.fetched_at = now - timedelta(days=get_settings().refresh_days - 1)
        status = "fetched"

    _stamp(product, now, scanned)
    if product.ingredients_text is None:
        _note_wanted(session, product.barcode, "no_ingredients", now)
        status = "no_ingredients"
    else:
        session.execute(
            delete(WantedBarcode).where(WantedBarcode.barcode.in_([*candidates, product.barcode]))
        )
    session.commit()
    return ProductLookup(product, status)


def recheck_wanted(
    session: Session,
    off: OffClient,
    now: datetime,
    limit: int = 100,
    fdc: FdcClient | None = None,
) -> int:
    """Re-fetch wanted barcodes unchecked for 7+ days; drop those that now have ingredients.

    `last_seen` doubles as the last-checked time: a still-missing barcode is stamped `now`.
    Returns the number of wanted rows resolved.
    """
    rows = session.scalars(
        select(WantedBarcode)
        .where(WantedBarcode.last_seen <= now - RECHECK_AFTER)
        .order_by(WantedBarcode.last_seen)
        .limit(limit)
    ).all()
    resolved = 0
    for row in rows:
        try:
            fresh, _, _ = _lookup(off, fdc, normalize_barcode(row.barcode), stopgap=False)
        except OffUnavailable as exc:
            log.warning("Open Food Facts unavailable, stopping recheck early: %s", exc)
            break
        if fresh is None:
            row.reason = "not_found"
            row.last_seen = now
            continue
        product = session.get(Product, fresh.barcode)
        if product is None:
            product = Product(barcode=fresh.barcode)
            session.add(product)
        elif "user" in (product.source or ""):
            if not fresh.ingredients_text:
                row.last_seen = now  # keep the shopper's data; ask again next week
                continue
            supersede_pending(session, product.barcode)
        _apply(product, fresh, now)
        if product.ingredients_text is None:
            row.reason = "no_ingredients"
            row.last_seen = now
        else:
            session.delete(row)
            resolved += 1
    session.commit()
    return resolved
