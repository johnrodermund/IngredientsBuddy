"""Shopper label-photo submissions: saving a checked reading, review state, superseding.

A submission fills a product we couldn't score (not in Open Food Facts/USDA, or there without an
ingredient list). Until the owner approves it, the product is "unreviewed": it is scored matching
only ingredients already in the database (KnowledgeBase.match_only) and kept out of Recent and the
open-data export. Photos never reach this module: only the text the shopper confirmed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.models import LabelSubmission, Product, WantedBarcode

UNREAD = "[?]"
Reason = Literal["has_ingredients", "not_wanted", "pending_exists", "unreadable_words"]


@dataclass
class SavedFields:
    """What the shopper confirmed on the check page (or the owner saved in review)."""

    name: str | None
    brand: str | None
    size_text: str | None
    ingredients_text: str
    serving_size_g: float | None
    nutriments: dict[str, float]
    category_tag: str | None


class SubmissionRefused(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


def latest_submission(session: Session, barcode: str) -> LabelSubmission | None:
    return session.scalars(
        select(LabelSubmission)
        .where(LabelSubmission.barcode == barcode)
        .order_by(LabelSubmission.created_at.desc(), LabelSubmission.id.desc())
        .limit(1)
    ).first()


def is_unreviewed(session: Session, product: Product) -> bool:
    """A shopper-filled product whose latest submission the owner hasn't approved yet."""
    if "user" not in (product.source or ""):
        return False
    latest = latest_submission(session, product.barcode)
    return latest is None or latest.status == "pending"


def supersede_pending(session: Session, barcode: str) -> int:
    """Open Food Facts or USDA now have this product's ingredients: pending submissions are moot."""
    result = session.execute(
        update(LabelSubmission)
        .where(LabelSubmission.barcode == barcode, LabelSubmission.status == "pending")
        .values(status="superseded")
    )
    return result.rowcount or 0


def _apply_fields(product: Product, fields: SavedFields, only_empty: bool) -> list[str]:
    """Set product fields from the shopper's; with only_empty, keep what the product already has.

    Returns the product fields that were set (so a rejection can clear exactly those).
    """
    wanted: dict[str, object] = {
        "name": fields.name or None,
        "brand": fields.brand or None,
        "ingredients_text": fields.ingredients_text.strip(),
        "nutriments": dict(fields.nutriments) or None,
        "serving_quantity": None if fields.serving_size_g is None else Decimal(str(fields.serving_size_g)),
        "off_categories": [fields.category_tag] if fields.category_tag else None,
    }
    filled = []
    for field, value in wanted.items():
        if value is None:
            continue
        if only_empty and field != "ingredients_text" and getattr(product, field):
            continue
        setattr(product, field, value)
        filled.append(field)
    return filled


def save_submission(
    session: Session,
    barcode_candidates: list[str],
    fields: SavedFields,
    read_json: dict,
    model: str,
    cost_usd: float,
    client_hash: str,
    now: datetime,
) -> Product:
    """Store a checked submission and fill (or create) its product. Commits.

    Refused when: the barcode isn't wanted, its product already has ingredients, a submission is
    already pending for it, or the ingredient list still contains an unread-word marker.
    """
    if UNREAD in fields.ingredients_text or not fields.ingredients_text.strip():
        raise SubmissionRefused("unreadable_words")
    product = session.scalars(select(Product).where(Product.barcode.in_(barcode_candidates))).first()
    known = [*barcode_candidates, *([product.barcode] if product else [])]
    if session.scalars(select(WantedBarcode).where(WantedBarcode.barcode.in_(known))).first() is None:
        raise SubmissionRefused("not_wanted")
    barcode = product.barcode if product is not None else barcode_candidates[-1]
    pending = session.scalar(
        select(LabelSubmission.id).where(
            LabelSubmission.barcode == barcode, LabelSubmission.status == "pending"
        )
    )
    if pending is not None:
        raise SubmissionRefused("pending_exists")
    if product is not None and product.ingredients_text:
        raise SubmissionRefused("has_ingredients")

    if product is None:
        # ON CONFLICT DO NOTHING, then fill whichever row is there (concurrent first saves).
        session.execute(
            insert(Product)
            .values(barcode=barcode, fetched_at=now, source="user", product_type="food")
            .on_conflict_do_nothing()
        )
        product = session.get(Product, barcode, populate_existing=True)
        assert product is not None
        filled = _apply_fields(product, fields, only_empty=False)
        product.source = "user"
    else:
        filled = _apply_fields(product, fields, only_empty=True)
        product.source = "off+user"
    product.product_type = product.product_type or "food"
    product.result = None
    product.rules_version = None
    product.last_scanned_at = now
    session.add(
        LabelSubmission(
            barcode=barcode,
            created_at=now,
            status="pending",
            read_json=read_json,
            saved_json=asdict(fields),
            client_hash=client_hash,
            model=model,
            cost_usd=Decimal(str(cost_usd)),
            filled_fields=filled,
        )
    )
    session.commit()
    return product
