"""'Score it anyway': shopper requests to score a product we call not food, and the owner's review.

A request never changes the product by itself: the shopper who asked sees a provisional score that
is not saved, and everyone else still sees "Not scored" until the owner approves. Approving sets
product.food_override, which makes is_not_food() false for good (it survives OFF refreshes).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ingredientsbuddy.models import Product, ScoreRequest
from ingredientsbuddy.scan import is_not_food

MAX_NOTE = 300
Reason = Literal["unknown_product", "already_food", "already_reviewed"]


class RequestRefused(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


def open_request(session: Session, barcode: str) -> ScoreRequest | None:
    return session.scalars(
        select(ScoreRequest).where(ScoreRequest.barcode == barcode, ScoreRequest.status == "pending")
    ).first()


def request_scoring(
    session: Session, barcode: str, note: str, client_hash: str, now: datetime
) -> ScoreRequest:
    """Open a request for this not-food product, or return the one already open."""
    product = session.get(Product, barcode)
    if product is None:
        raise RequestRefused("unknown_product")
    if not is_not_food(product):
        raise RequestRefused("already_food")
    existing = open_request(session, barcode)
    if existing is not None:
        return existing
    req = ScoreRequest(
        barcode=barcode, note=(note or "").strip()[:MAX_NOTE], client_hash=client_hash, created_at=now
    )
    session.add(req)
    try:
        session.commit()
    except IntegrityError:  # another shopper opened one at the same moment
        session.rollback()
        existing = open_request(session, barcode)
        if existing is None:
            raise
        return existing
    return req


def _pending(session: Session, request_id: int) -> ScoreRequest:
    req = session.get(ScoreRequest, request_id, with_for_update=True)
    if req is None or req.status != "pending":
        raise RequestRefused("already_reviewed")
    return req


def approve_request(session: Session, request_id: int, now: datetime) -> None:
    req = _pending(session, request_id)
    product = session.get(Product, req.barcode)
    if product is None:
        raise RequestRefused("unknown_product")
    product.food_override = True
    product.result = None  # build a fresh result on the next view
    product.rules_version = None
    req.status, req.reviewed_at = "approved", now
    session.commit()


def reject_request(session: Session, request_id: int, review_note: str | None, now: datetime) -> None:
    req = _pending(session, request_id)
    req.status, req.reviewed_at = "rejected", now
    req.review_note = (review_note or "").strip()[:MAX_NOTE] or None
    session.commit()
