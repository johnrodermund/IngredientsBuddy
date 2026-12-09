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

from sqlalchemy import ColumnElement, delete, not_, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ingredientsbuddy import tracing
from ingredientsbuddy.models import LabelSubmission, Product, WantedBarcode
from ingredientsbuddy.nobarcode import ingredient_names, is_nb_id
from ingredientsbuddy.off import thread_key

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


def visible_clause() -> ColumnElement[bool]:
    """SQL twin of `not is_unreviewed`: products shown in Recent scans and exported as open data."""
    latest = (
        select(LabelSubmission.status)
        .where(LabelSubmission.barcode == Product.barcode)
        .order_by(LabelSubmission.created_at.desc(), LabelSubmission.id.desc())
        .limit(1)
        .correlate(Product)
        .scalar_subquery()
    )
    return or_(not_(Product.source.contains("user")), latest == "approved")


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


def _pending_id(session: Session, barcode: str) -> int | None:
    return session.scalar(
        select(LabelSubmission.id).where(
            LabelSubmission.barcode == barcode, LabelSubmission.status == "pending"
        )
    )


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
    if _pending_id(session, barcode) is not None:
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
    _add_submission(session, barcode, fields, read_json, model, cost_usd, client_hash, now, filled)
    try:
        session.commit()
    except IntegrityError:
        # Another save of this barcode got in between the check above and here (the database
        # allows one pending submission per barcode).
        session.rollback()
        raise SubmissionRefused("pending_exists") from None
    return product


def _add_submission(
    session: Session, barcode: str, fields: SavedFields, read_json: dict, model: str, cost_usd: float,
    client_hash: str, now: datetime, filled: list[str],
) -> None:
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


# -- owner review ---------------------------------------------------------------------------

# What a product field goes back to when the shopper's value is removed.
_EMPTY: dict[str, object] = {
    "name": None,
    "brand": None,
    "ingredients_text": None,
    "nutriments": {},
    "serving_quantity": None,
    "off_categories": [],
}


def _owner_apply(product: Product, fields: SavedFields, sub: LabelSubmission) -> None:
    """Apply the owner's edits: every field of a shopper-created product; for an OFF product
    filled by a shopper, only the fields the shopper filled (or that are still empty)."""
    values: dict[str, object] = {
        "name": fields.name or None,
        "brand": fields.brand or None,
        "ingredients_text": fields.ingredients_text.strip(),
        "nutriments": dict(fields.nutriments),
        "serving_quantity": None if fields.serving_size_g is None else Decimal(str(fields.serving_size_g)),
        "off_categories": [fields.category_tag] if fields.category_tag else [],
    }
    filled = list(sub.filled_fields or [])
    for name, value in values.items():
        ours = product.source == "user" or name in filled or name == "ingredients_text"
        if not ours and getattr(product, name):
            continue  # OFF's own data stays
        if not ours and not value:
            continue
        setattr(product, name, value if value or value == 0 else _EMPTY[name])
        if name not in filled:
            filled.append(name)
    sub.filled_fields = filled
    sub.saved_json = asdict(fields)
    if is_nb_id(product.barcode):  # the id stays; matching uses the current list
        product.ingredient_names = ingredient_names(product.ingredients_text or "")
    product.result = None
    product.rules_version = None


def _rebuild(session: Session, deps, product: Product) -> None:
    from ingredientsbuddy.scan import build_result  # scan imports this module

    build_result(session, deps, product)


def update_pending(session: Session, submission_id: int, fields: SavedFields, deps) -> None:
    """Save the owner's edits and keep the submission pending (still scored match-only)."""
    sub = session.get(LabelSubmission, submission_id)
    product = session.get(Product, sub.barcode) if sub else None
    if sub is None or product is None or sub.status != "pending":
        raise LookupError(submission_id)
    _owner_apply(product, fields, sub)
    session.commit()
    _rebuild(session, deps, product)


def _thread(session: Session, submission_id: int, *rest: object) -> str | None:
    sub = session.get(LabelSubmission, submission_id)
    return thread_key(sub.barcode) if sub else None


@tracing.traced(
    "submission approved",
    inputs=lambda session, submission_id, *rest: {"submission": submission_id},
    thread=_thread,
    outputs=lambda _: {"outcome": "approved"},
)
def approve(session: Session, submission_id: int, fields: SavedFields, deps, now: datetime) -> None:
    """Accept the submission (with the owner's edits) and rebuild the product with research on."""
    sub = session.get(LabelSubmission, submission_id)
    product = session.get(Product, sub.barcode) if sub else None
    if sub is None or product is None or sub.status != "pending":
        raise LookupError(submission_id)
    _owner_apply(product, fields, sub)
    sub.status = "approved"
    sub.reviewed_at = now
    session.commit()
    _rebuild(session, deps, product)  # no longer unreviewed: new ingredients are researched


@tracing.traced(
    "submission rejected",
    inputs=lambda session, submission_id, *rest: {"submission": submission_id},
    thread=_thread,
    outputs=lambda _: {"outcome": "rejected"},
)
def reject(session: Session, submission_id: int, note: str | None, now: datetime) -> None:
    """Remove the shopper's data: a shopper-created product is deleted; an OFF product gets the
    fields the shopper filled cleared again."""
    from ingredientsbuddy.models import ProductIngredient, ProductIngredientSource

    sub = session.get(LabelSubmission, submission_id)
    if sub is None or sub.status != "pending":
        raise LookupError(submission_id)
    product = session.get(Product, sub.barcode)
    if product is not None:
        session.execute(delete(ProductIngredient).where(ProductIngredient.barcode == product.barcode))
        # Label claims came from the shopper's label; web claims don't depend on it.
        session.execute(
            delete(ProductIngredientSource).where(
                ProductIngredientSource.barcode == product.barcode, ProductIngredientSource.evidence == "label"
            )
        )
        if product.source == "user":
            session.delete(product)
        else:
            for name in sub.filled_fields or []:
                setattr(product, name, _EMPTY.get(name))
            product.ingredients_text = None
            product.source = "off"
            product.result = None
            product.rules_version = None
    sub.status = "rejected"
    sub.review_note = (note or "").strip() or None
    sub.reviewed_at = now
    session.commit()
