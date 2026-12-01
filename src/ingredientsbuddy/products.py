import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Literal

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.fdc import FdcClient
from ingredientsbuddy.models import Product, WantedBarcode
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


def _fetch_any(off: OffClient, candidates: list[str]) -> OffProduct | None:
    for candidate in candidates:
        found = off.fetch(candidate)
        if found is not None:
            return found
    return None


def _lookup(off: OffClient, fdc: FdcClient | None, candidates: list[str]) -> OffProduct | None:
    """OFF first; USDA only fills a product OFF lacks, or OFF's missing ingredient list.

    USDA never overrides OFF data: for an OFF product without ingredients it supplies the
    ingredients, nutrition and serving size (and categories only when OFF has none).
    OffUnavailable propagates as before; USDA failures read as "USDA has nothing".
    """
    found = _fetch_any(off, candidates)
    if fdc is None or (found is not None and found.ingredients_text):
        return found
    usda = next((p for c in candidates if (p := fdc.fetch(c)) is not None), None)
    if usda is None or not usda.ingredients_text:
        return found
    if found is None:
        # Stored as EAN-13 for a UPC-A scan (the last candidate), like OFF's records.
        return replace(usda, barcode=candidates[-1])
    return replace(
        found,
        ingredients_text=usda.ingredients_text,
        nutriments=usda.nutriments,
        serving_quantity=usda.serving_quantity,
        categories=found.categories or usda.categories,
        source="off+usda",
    )


def _apply(product: Product, off_product: OffProduct, now: datetime) -> None:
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
    product.source = off_product.source
    product.fetched_at = now
    if changed:
        product.result = None
        product.rules_version = None


def get_product(
    session: Session, off: OffClient, code: str, now: datetime, fdc: FdcClient | None = None
) -> ProductLookup:
    candidates = normalize_barcode(code)
    cached = session.scalars(select(Product).where(Product.barcode.in_(candidates))).first()
    status: Status

    if cached is not None:
        stale = now - cached.fetched_at > timedelta(days=get_settings().refresh_days)
        fresh = None if not stale else _lookup(off, fdc, [cached.barcode])
        if not stale or fresh is None:
            # Fresh enough, or OFF no longer lists it: keep what we have, and restamp
            # so we do not ask OFF again on every scan.
            if stale:
                cached.fetched_at = now
            cached.last_scanned_at = now
            if cached.ingredients_text:
                session.commit()
                return ProductLookup(cached, "cached")
            _note_wanted(session, cached.barcode, "no_ingredients", now)
            session.commit()
            return ProductLookup(cached, "no_ingredients")
        product = cached
        _apply(product, fresh, now)
        status = "refreshed"
    else:
        fresh = _lookup(off, fdc, candidates)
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
        status = "fetched"

    product.last_scanned_at = now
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
            fresh = _lookup(off, fdc, normalize_barcode(row.barcode))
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
        _apply(product, fresh, now)
        if product.ingredients_text is None:
            row.reason = "no_ingredients"
            row.last_seen = now
        else:
            session.delete(row)
            resolved += 1
    session.commit()
    return resolved
