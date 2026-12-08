"""Allergen web checks as stored rows: start (reuse, limits, own budget), run in the background,
fail interrupted ones, and owner review. A check never changes our allergen data."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import Literal

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ingredientsbuddy import tracing
from ingredientsbuddy.allergen_check import CheckOutcome, ProductFacts, disagrees
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.llm import ALLERGEN_KEYS
from ingredientsbuddy.models import AllergenCheck, OriginCheck, Product, SourceCheck
from ingredientsbuddy.off import thread_key

log = logging.getLogger(__name__)
# Longer than the slowest possible check (5 calls x 90 s timeout x 2 tries = 15 min), so the sweep
# never fails a check that is still working.
STALE_AFTER = timedelta(minutes=20)
VISIBLE = ("done", "reviewed")
Reason = Literal[
    "unknown_product", "bad_scope", "client_limit", "daily_limit", "budget", "already_reviewed",
    "nothing_open",  # source checks: an "all" request when every line has been checked already
]
Agent = Callable[[ProductFacts, list[str]], CheckOutcome]
# The check tables that share the limit, finish and stale-sweep helpers below.
CheckTable = type[AllergenCheck] | type[SourceCheck] | type[OriginCheck]


class CheckRefused(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason: Reason = reason


def _scope_keys(scope: str | None) -> list[str]:
    return [scope] if scope else list(ALLERGEN_KEYS)


def _reusable(session: Session, barcode: str, scope: str | None, now: datetime) -> AllergenCheck | None:
    """A running check for this product and scope, or a recent visible one that answers it."""
    same_scope = AllergenCheck.scope.is_(None) if scope is None else AllergenCheck.scope == scope
    running = session.scalars(
        select(AllergenCheck).where(
            AllergenCheck.barcode == barcode, AllergenCheck.status == "running", same_scope
        )
    ).first()
    if running is not None:
        return running
    answers = AllergenCheck.scope.is_(None) if scope is None else or_(
        AllergenCheck.scope.is_(None), AllergenCheck.scope == scope
    )
    since = now - timedelta(days=get_settings().allergen_check_reuse_days)
    return session.scalars(
        select(AllergenCheck)
        .where(
            AllergenCheck.barcode == barcode,
            AllergenCheck.status.in_(VISIBLE),
            AllergenCheck.created_at >= since,
            answers,
        )
        .order_by(AllergenCheck.created_at.desc(), AllergenCheck.id.desc())
    ).first()


def counted_today(table: CheckTable, now: datetime):
    """Checks in `table` that count against today's limits: created since UTC midnight, minus failures
    that never reached a paid call."""
    midnight = datetime.combine(now.date(), time(0), tzinfo=now.tzinfo)
    return (
        table.created_at >= midnight,
        table.created_at < midnight + timedelta(days=1),
        ~(
            (table.status == "failed")
            & (func.coalesce(table.cost_usd, 0) == 0)
            & (func.coalesce(table.searches, 0) == 0)
        ),
    )


def refuse_over_limits(
    session: Session, table: CheckTable, client_hash: str, now: datetime,
    per_client: int, per_day: int, daily_usd: float,
) -> None:
    """Raise CheckRefused when today's rows in `table` reach the shopper's limit, the site-wide limit
    or the daily dollar budget. Each kind of check counts only its own table."""
    today = counted_today(table, now)
    mine = session.scalar(select(func.count()).select_from(table).where(table.client_hash == client_hash, *today))
    if mine >= per_client:
        raise CheckRefused("client_limit")
    everyone = session.scalar(select(func.count()).select_from(table).where(*today))
    if everyone >= per_day:
        raise CheckRefused("daily_limit")
    spent = session.scalar(select(func.coalesce(func.sum(table.cost_usd), 0)).where(*today[:2]))
    if Decimal(spent) >= Decimal(str(daily_usd)):
        raise CheckRefused("budget")


def start_check(
    session: Session, barcode: str, scope: str | None, client_hash: str, now: datetime
) -> tuple[AllergenCheck, bool]:
    """The check to show for this request, and whether it is new (the caller then runs it)."""
    if session.get(Product, barcode) is None:
        raise CheckRefused("unknown_product")
    if scope is not None and scope not in ALLERGEN_KEYS:
        raise CheckRefused("bad_scope")
    existing = _reusable(session, barcode, scope, now)
    if existing is not None:
        return existing, False
    settings = get_settings()
    refuse_over_limits(
        session, AllergenCheck, client_hash, now, settings.allergen_checks_per_client_per_day,
        settings.allergen_checks_per_day, settings.allergen_check_daily_usd,
    )
    check = AllergenCheck(
        barcode=barcode, scope=scope, status="running", client_hash=client_hash, created_at=now,
        model=settings.allergen_check_model,
    )
    session.add(check)
    try:
        session.commit()
    except IntegrityError:  # someone started the same check a moment ago
        session.rollback()
        existing = _reusable(session, barcode, scope, now)
        if existing is None:
            raise
        return existing, False
    return check, True


def page_states(product: Product) -> dict[str, str]:
    """Our page's allergen states for this product ({} when it has no stored result)."""
    results = ((product.result or {}).get("allergens") or {}).get("results") or []
    return {r["key"]: r["state"] for r in results if isinstance(r, dict) and "key" in r and "state" in r}


@tracing.traced(
    "allergen check",
    inputs=lambda check_id, agent: {"check_id": check_id},
    outputs=lambda result: result or {},
)
def _run(check_id: int, agent: Agent) -> dict | None:
    with session_scope() as session:
        check = session.get(AllergenCheck, check_id)
        if check is None or check.status != "running":
            return None
        tz = check.created_at.tzinfo
        product = session.get(Product, check.barcode)
        if product is None:
            check.status, check.error, check.finished_at = "failed", "unknown_product", datetime.now(tz)
            return None
        tracing.note(thread_id=thread_key(check.barcode), scope=check.scope or "all")
        facts = ProductFacts(check.barcode, product.name, product.brand, product.ingredients_text, page_states(product))
        scope = _scope_keys(check.scope)
    # The session is closed here: no pooled connection or open transaction while the agent searches.
    try:
        outcome = agent(facts, scope)
    except Exception as exc:  # the shopper sees "couldn't finish" and can retry
        log.warning("allergen check %s failed: %s", check_id, type(exc).__name__)
        finish(
            AllergenCheck, check_id, tz, "failed", error=type(exc).__name__,
            cost_usd=money(getattr(exc, "cost_usd", 0.0)), searches=int(getattr(exc, "searches", 0) or 0),
        )
        return {"outcome": "failed", "error": type(exc).__name__}
    flag = disagrees(outcome.verdicts, facts.page_states)
    stored = finish(
        AllergenCheck, check_id, tz, "done", result_json=outcome.to_json(), disagrees=flag,
        searches=outcome.searches, cost_usd=money(outcome.cost_usd),
    )
    return {
        "outcome": "done" if stored else "finished after it was marked failed",
        "disagrees": flag,
        "searches": outcome.searches,
        "cost_usd": outcome.cost_usd,
        "verdicts": {v.allergen: v.verdict for v in outcome.verdicts},
    }


def money(value: float | None) -> Decimal:
    return Decimal(str(round(value or 0.0, 6)))


def finish(
    table: CheckTable, check_id: int, tz, status: str,
    then: Callable[[Session], None] | None = None, **values,
) -> bool:
    """Store a finished check, but only while it is still running; `then` runs in the same transaction
    when it was stored. A check the stale sweep already failed keeps that status; only its spend is
    recorded, so the limits still count it."""
    with session_scope() as session:
        stored = session.execute(
            update(table)
            .where(table.id == check_id, table.status == "running")
            .values(status=status, finished_at=datetime.now(tz), **values)
        ).rowcount
        if stored and then is not None:
            then(session)
        if not stored:
            session.execute(
                update(table)
                .where(table.id == check_id)
                .values(cost_usd=values["cost_usd"], searches=values["searches"])
            )
    return bool(stored)


def run_check(check_id: int, agent: Agent) -> None:
    """Run one stored check to the end (done or failed). Never raises."""
    try:
        _run(check_id, agent)
    except Exception:
        log.exception("allergen check %s crashed", check_id)


def launch(check_id: int, agent: Agent) -> None:
    threading.Thread(target=run_check, args=(check_id, agent), daemon=True, name=f"allergen-check-{check_id}").start()


def fail_stale(session: Session, now: datetime, table: CheckTable = AllergenCheck) -> int:
    """Checks left running by a restart: mark them failed so their page stops waiting."""
    result = session.execute(
        update(table)
        .where(table.status == "running", table.created_at < now - STALE_AFTER)
        .values(status="failed", error="interrupted", finished_at=now)
    )
    session.commit()
    return result.rowcount or 0


def latest_visible(session: Session, barcode: str) -> AllergenCheck | None:
    return session.scalars(
        select(AllergenCheck)
        .where(AllergenCheck.barcode == barcode, AllergenCheck.status.in_(VISIBLE))
        .order_by(AllergenCheck.created_at.desc(), AllergenCheck.id.desc())
    ).first()


def _done(session: Session, check_id: int) -> AllergenCheck:
    check = session.get(AllergenCheck, check_id, with_for_update=True)
    if check is None or check.status != "done":
        raise CheckRefused("already_reviewed")
    return check


def approve_check(session: Session, check_id: int, now: datetime) -> None:
    check = _done(session, check_id)
    check.status, check.reviewed_at = "reviewed", now
    session.commit()


def reject_check(session: Session, check_id: int, note: str | None, now: datetime) -> None:
    check = _done(session, check_id)
    check.status, check.reviewed_at = "rejected", now
    check.review_note = (note or "").strip()[:300] or None
    session.commit()
