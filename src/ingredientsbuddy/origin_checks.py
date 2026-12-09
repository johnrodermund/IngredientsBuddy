"""Origin web checks as stored rows: what a check asks about, start (reuse, limits, own budget), run in
the background, fail interrupted ones, and which claims a product page shows.

Follows source_checks.py and shares the allergen checks' limit, finish and stale-sweep helpers; the
limits and the budget count origin_check rows only. A check never changes a product's result, score
or allergen data: its claims are display only, even when reviewed.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ingredientsbuddy import places, tracing
from ingredientsbuddy.allergen_check import ProductFacts
from ingredientsbuddy.allergen_checks import (
    CheckRefused,
    finish,
    money,
    page_states,
    refuse_over_limits,
)
from ingredientsbuddy.allergen_checks import fail_stale as _fail_stale
from ingredientsbuddy.config import Settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.models import OriginCheck, Product, ProductOriginClaim
from ingredientsbuddy.off import thread_key
from ingredientsbuddy.origin_check import (
    KINDS,
    PLACE_MAX,
    PRODUCT,
    OriginClaim,
    OriginOutcome,
    Subject,
)
from ingredientsbuddy.scan import NOT_RESEARCHING, ScanResult
from ingredientsbuddy.source_checks import stored_result

__all__ = [
    "CheckRefused", "ReviewCheck", "State", "approve_all", "approve_claim", "fail_stale", "is_finding", "is_web_url",
    "latest_check", "launch", "reject_claim", "review_checks", "run_check", "running_check", "scope_for",
    "shown_claims", "start_check", "state",
]

log = logging.getLogger(__name__)
Agent = Callable[[ProductFacts, list[Subject]], OriginOutcome]
State = Literal["open", "claims", "checked_none", "closed", "running"]

MAX_INGREDIENTS = 8
SKIPPED_NAMES = frozenset({"water", "salt"})
SKIPPED_STATUSES = frozenset({"pending_research", *NOT_RESEARCHING})


def is_web_url(url: Any) -> bool:
    """Only http(s) links are rendered as links; a url that doesn't parse ("http://[bad") is none."""
    try:
        return isinstance(url, str) and urlsplit(url).scheme in ("http", "https")
    except ValueError:
        return False


def is_finding(claim: OriginClaim | ProductOriginClaim) -> bool:
    """The one rule for what counts as a finding: a claim with a quote and an http(s) link. Anything
    else is never stored, shown, counted by `state` or exported."""
    return bool(claim.quote) and is_web_url(claim.url)


def scope_for(result: ScanResult) -> list[Subject]:
    """What a check asks about: the product itself (subject 0) first, then the first eight distinct
    researched ingredients in label order, skipping water and salt (by canonical or label name)."""
    scope = [Subject(PRODUCT, "")]
    seen: set[int] = set()
    for item in result.items:
        info = item.info
        if len(seen) == MAX_INGREDIENTS:
            break
        if info.id == PRODUCT or info.id in seen or info.status in SKIPPED_STATUSES:
            continue
        if {info.canonical_name.strip().lower(), item.parsed.name.strip().lower()} & SKIPPED_NAMES:
            continue
        seen.add(info.id)
        scope.append(Subject(info.id, item.parsed.name))
    return scope


def latest_check(session: Session, barcode: str) -> OriginCheck | None:
    """The rule for which claims count: the product's latest finished (done) check, by created_at,
    then id. Running and failed checks never count; older checks' claims are history."""
    return session.scalars(
        select(OriginCheck)
        .where(OriginCheck.barcode == barcode, OriginCheck.status == "done")
        .order_by(OriginCheck.created_at.desc(), OriginCheck.id.desc())
    ).first()


def _claims(session: Session, check: OriginCheck) -> list[ProductOriginClaim]:
    return list(session.scalars(
        select(ProductOriginClaim).where(ProductOriginClaim.check_id == check.id).order_by(ProductOriginClaim.id)
    ))


def shown_claims(session: Session, barcode: str) -> list[ProductOriginClaim]:
    """The claims a product page shows: the non-rejected findings (`is_finding`) of `latest_check`, in
    stored order."""
    check = latest_check(session, barcode)
    return [c for c in _claims(session, check) if c.status != "rejected" and is_finding(c)] if check is not None else []


def running_check(session: Session, barcode: str) -> OriginCheck | None:
    return session.scalars(
        select(OriginCheck).where(OriginCheck.barcode == barcode, OriginCheck.status == "running")
    ).first()


def state(session: Session, product: Product, now: datetime, reuse_days: int) -> State:
    """Where the product's origin check stands.

    - "claims": the latest finished check has a finding (`is_finding`) that is not rejected. Never
      re-opens, so a reviewed claim is never replaced by a later run; only the owner rejecting it
      removes it.
    - "checked_none" (found nothing) / "closed" (every finding rejected): while that check is inside
      the reuse window.
    - "running": otherwise, while a check is running.
    - "open": otherwise; a new check can be started.
    """
    check = latest_check(session, product.barcode)
    if check is not None:
        claims = [c for c in _claims(session, check) if is_finding(c)]
        if any(c.status != "rejected" for c in claims):
            return "claims"
        if check.created_at >= now - timedelta(days=reuse_days):
            return "closed" if claims else "checked_none"
    if running_check(session, product.barcode) is not None:
        return "running"
    return "open"


def start_check(
    session: Session, settings: Settings, product: Product | None, client_hash: str, now: datetime
) -> tuple[int, bool]:
    """The check to show for this request, and whether it is new (the caller then runs it).

    A running check is joined; a product whose state is not open gets its latest finished check.
    Otherwise the origin check's own limits and budget apply and a running row is inserted. Refused
    ("unknown_product", "bad_scope" without a stored result, or a limit) with no row and no spend.
    """
    if product is None:
        raise CheckRefused("unknown_product")
    if stored_result(product) is None:
        raise CheckRefused("bad_scope")
    running = running_check(session, product.barcode)
    if running is not None:
        return running.id, False
    if state(session, product, now, settings.origin_check_reuse_days) != "open":
        latest = latest_check(session, product.barcode)
        assert latest is not None  # claims, checked_none and closed all come from a finished check
        return latest.id, False
    refuse_over_limits(
        session, OriginCheck, client_hash, now, settings.origin_checks_per_client_per_day,
        settings.origin_checks_per_day, settings.origin_check_daily_usd,
    )
    check = OriginCheck(
        barcode=product.barcode, status="running", client_hash=client_hash, created_at=now,
        model=settings.origin_check_model,
    )
    session.add(check)
    try:
        session.commit()
    except IntegrityError:  # someone started a check for this product a moment ago
        session.rollback()
        running = running_check(session, product.barcode)
        if running is None:
            raise
        return running.id, False
    return check.id, True


def _countries(texts: Iterable[str] | None) -> set[str]:
    """The countries an Open Food Facts place list resolves to (multi-country regions have none)."""
    return {p.country for p in places.resolve(texts or []).places if p.country}


def _country(claim: OriginClaim) -> str | None:
    place = places.get(claim.place_key) if claim.place_key else None
    return place.country if place is not None else None


def flagged(claims: Iterable[OriginClaim], manufacturing_places: list[str] | None, origins: list[str] | None) -> bool:
    """Whether the owner should look first: a "made" claim's country is not among the countries of
    `manufacturing_places`, or a "grown" claim's country differs from `origins` when that names exactly
    one country. Empty or unresolved Open Food Facts fields, and claims with no country, never flag."""
    made_in, grown_in = _countries(manufacturing_places), _countries(origins)
    for claim in claims:
        country = _country(claim)
        if country is None:
            continue
        if claim.kind == "made" and made_in and country not in made_in:
            return True
        if claim.kind == "grown" and len(grown_in) == 1 and country not in grown_in:
            return True
    return False


@tracing.traced(
    "origin check",
    inputs=lambda check_id, agent: {"check_id": check_id},
    outputs=lambda result: result or {},
)
def _run(check_id: int, agent: Agent) -> dict | None:
    with session_scope() as session:
        check = session.get(OriginCheck, check_id)
        if check is None or check.status != "running":
            return None
        tz, barcode = check.created_at.tzinfo, check.barcode
        product = session.get(Product, barcode)
        result = stored_result(product) if product is not None else None
        if result is None:  # nothing to ask about: fail before any paid call
            check.status, check.finished_at = "failed", datetime.now(tz)
            check.error = "unknown_product" if product is None else "bad_scope"
            return {"outcome": "failed", "error": check.error}
        tracing.note(thread_id=thread_key(barcode))
        scope = scope_for(result)
        facts = ProductFacts(barcode, product.name, product.brand, product.ingredients_text, page_states(product))
        made_places, origins = list(product.manufacturing_places or []), list(product.origins or [])
    # The session is closed here: no pooled connection or open transaction while the agent searches.
    try:
        outcome = agent(facts, scope)
    except Exception as exc:  # the shopper sees "couldn't finish" and can retry
        log.warning("origin check %s failed: %s", check_id, type(exc).__name__)
        finish(
            OriginCheck, check_id, tz, "failed", error=type(exc).__name__,
            cost_usd=money(getattr(exc, "cost_usd", 0.0)), searches=int(getattr(exc, "searches", 0) or 0),
        )
        return {"outcome": "failed", "error": type(exc).__name__}
    names = {x.ingredient_id: x.label_name for x in scope if x.ingredient_id != PRODUCT}
    # The agent is a parameter: keep only well-formed findings about the product (where it is made)
    # or an ingredient in scope. With none left, the check found nothing (checked_none).
    claims = [
        c for c in outcome.claims
        if is_finding(c)
        and (c.kind == "made" if c.ingredient_id in (None, PRODUCT) else c.ingredient_id in names)
        and c.kind in KINDS and c.place_text and len(c.place_text) <= PLACE_MAX
    ]
    flag = flagged(claims, made_places, origins)

    def store(session: Session) -> None:
        if flag:
            session.execute(update(OriginCheck).where(OriginCheck.id == check_id).values(flagged=True))
        session.add_all(
            ProductOriginClaim(
                barcode=barcode, ingredient_id=c.ingredient_id or None, label_name=names.get(c.ingredient_id or 0),
                kind=c.kind, place_text=c.place_text,
                place_key=c.place_key if c.place_key and places.get(c.place_key) else None,
                quote=c.quote, url=c.url, title=c.title, status="unreviewed", check_id=check_id,
                created_at=datetime.now(tz),
            )
            for c in claims
        )

    spend = {"searches": outcome.searches, "cost_usd": money(outcome.cost_usd)}
    try:
        stored = finish(OriginCheck, check_id, tz, "done", then=store, **spend)
    except Exception as exc:  # storing rolled back with the status: record the failure and the spend
        log.warning("origin check %s could not store its claims: %s", check_id, type(exc).__name__)
        error = f"store failed: {type(exc).__name__}"
        finish(OriginCheck, check_id, tz, "failed", error=error, **spend)
        return {"outcome": "failed", "error": error, "searches": outcome.searches, "cost_usd": outcome.cost_usd}
    return {
        "outcome": "done" if stored else "finished after it was marked failed",
        "claims": len(claims) if stored else 0,
        "flagged": flag,
        "searches": outcome.searches,
        "cost_usd": outcome.cost_usd,
    }


def run_check(check_id: int, agent: Agent) -> None:
    """Run one stored check to the end (done with its claims, or failed with none). Never raises."""
    try:
        _run(check_id, agent)
    except Exception:
        log.exception("origin check %s crashed", check_id)


def launch(check_id: int, agent: Agent) -> None:
    threading.Thread(target=run_check, args=(check_id, agent), daemon=True, name=f"origin-check-{check_id}").start()


# -- owner review ------------------------------------------------------------------------------


def _unreviewed(session: Session, claim_id: int) -> ProductOriginClaim:
    claim = session.get(ProductOriginClaim, claim_id, with_for_update=True)
    if claim is None or claim.status != "unreviewed":
        raise CheckRefused("already_reviewed")
    return claim


def approve_claim(session: Session, claim_id: int, now: datetime) -> None:
    """Mark one unreviewed claim reviewed; the product page then rates it via `origins.rating_for`."""
    claim = _unreviewed(session, claim_id)
    claim.status, claim.reviewed_at = "reviewed", now
    session.commit()


def reject_claim(session: Session, claim_id: int, note: str | None, now: datetime) -> None:
    """Mark one unreviewed claim rejected (hidden from the product page), keeping the owner's note."""
    claim = _unreviewed(session, claim_id)
    claim.status, claim.reviewed_at = "rejected", now
    claim.review_note = (note or "").strip()[:300] or None
    session.commit()


def approve_all(session: Session, check_id: int, now: datetime) -> int:
    """Approve every unreviewed claim of one check; returns how many."""
    result = session.execute(
        update(ProductOriginClaim)
        .where(ProductOriginClaim.check_id == check_id, ProductOriginClaim.status == "unreviewed")
        .values(status="reviewed", reviewed_at=now)
    )
    session.commit()
    return result.rowcount or 0


@dataclass(frozen=True)
class ReviewCheck:
    check: OriginCheck
    product: Product | None
    claims: tuple[ProductOriginClaim, ...]  # in stored order
    unreviewed: int


def review_checks(session: Session, limit: int = 200) -> list[ReviewCheck]:
    """The admin review list: finished and failed checks (running ones are not shown, as on the
    source-check page), flagged first, then newest; each with its claims in stored order."""
    rows = session.execute(
        select(OriginCheck, Product)
        .outerjoin(Product, Product.barcode == OriginCheck.barcode)
        .where(OriginCheck.status.in_(("done", "failed")))
        .order_by(OriginCheck.flagged.desc(), OriginCheck.created_at.desc(), OriginCheck.id.desc())
        .limit(limit)
    ).all()
    claims: dict[int, list[ProductOriginClaim]] = defaultdict(list)
    if rows:
        for claim in session.scalars(
            select(ProductOriginClaim)
            .where(ProductOriginClaim.check_id.in_([c.id for c, _ in rows]))
            .order_by(ProductOriginClaim.id)
        ):
            claims[claim.check_id].append(claim)
    return [
        ReviewCheck(c, p, tuple(claims[c.id]), sum(1 for claim in claims[c.id] if claim.status == "unreviewed"))
        for c, p in rows
    ]


def fail_stale(session: Session, now: datetime) -> int:
    """Origin checks left running by a restart: mark them failed so their page stops waiting."""
    return _fail_stale(session, now, OriginCheck)
