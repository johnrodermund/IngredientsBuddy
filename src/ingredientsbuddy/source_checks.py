"""Ingredient source web checks as stored rows: which ingredients are open, start (reuse, limits, own
budget), run in the background, fail interrupted ones, per-claim owner review, and the source line
each eligible ingredient shows.

Follows allergen_checks.py and shares its limit, finish and stale-sweep helpers; the limits and the
budget count source_check rows only. A check never changes a product's result or allergen data: web
claims are display only, even when reviewed.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import distinct, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ingredientsbuddy import tracing
from ingredientsbuddy.allergen_check import ProductFacts
from ingredientsbuddy.allergen_checks import (
    CheckRefused,
    finish,
    money,
    page_states,
    refuse_over_limits,
)
from ingredientsbuddy.allergen_checks import fail_stale as _fail_stale
from ingredientsbuddy.allergens import source_keys
from ingredientsbuddy.config import Settings, get_settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.models import Ingredient, Product, ProductIngredientSource, SourceCheck
from ingredientsbuddy.off import thread_key
from ingredientsbuddy.scan import ScanResult
from ingredientsbuddy.source_check import OpenIngredient, SourceClaim, SourceOutcome
from ingredientsbuddy.sourcing import is_eligible, stated_sources
from ingredientsbuddy.submissions import visible_clause
from ingredientsbuddy.types import ResolvedItem

__all__ = [
    "CheckRefused", "ReviewCheck", "SourceLine", "UnlistedSource", "allergen_bearing", "approve_all",
    "approve_claim", "claim_current", "covers", "fail_stale",
    "flag_label_disagreements", "latest_checks", "launch",
    "open_ingredients", "reject_claim", "review_checks", "run_check", "source_lines", "start_check", "stored_result",
    "unlisted_sources",
]

log = logging.getLogger(__name__)
Agent = Callable[[ProductFacts, list[OpenIngredient]], SourceOutcome]


@dataclass(frozen=True)
class _Eligible:
    ingredient_id: int
    label_name: str
    source_materials: tuple[str, ...]
    stated: tuple[str, ...]  # every source any of its listings states, KB order


def _eligible(result: ScanResult) -> list[_Eligible]:
    """The result's eligible ingredients, one per ingredient id, in label order."""
    first: dict[int, ResolvedItem] = {}
    stated: dict[int, set[str]] = defaultdict(set)
    for item in result.items:
        if not is_eligible(item.info):
            continue
        first.setdefault(item.info.id, item)
        stated[item.info.id].update(stated_sources(item.parsed, item.info))
    return [
        _Eligible(i, it.parsed.name, it.info.source_materials,
                  tuple(m for m in it.info.source_materials if m in stated[i]))
        for i, it in first.items()
    ]


def open_ingredients(result: ScanResult) -> list[OpenIngredient]:
    """Eligible ingredients whose label states no source, one per ingredient id, in label order."""
    return [OpenIngredient(e.ingredient_id, e.label_name, e.source_materials) for e in _eligible(result) if not e.stated]


def allergen_bearing(result: ScanResult) -> set[int]:
    """Eligible ingredients one of whose possible source materials points to an allergen: a web
    source for them would matter for the allergen list (which it never changes)."""
    return {e.ingredient_id for e in _eligible(result) if any(source_keys(m) for m in e.source_materials)}


def stored_result(product: Product) -> ScanResult | None:
    """The product's stored scan result, or None when it has none or it no longer loads."""
    if not product.result:
        return None
    try:
        return ScanResult.from_json(product.result)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def covers(check: SourceCheck, ingredient_id: int) -> bool:
    """Whether a check asked (or, while running, will ask) about this ingredient: its `covered` ids. A
    row from before `covered` existed falls back to its scope: its one ingredient, or all for None."""
    if check.covered is not None:
        return ingredient_id in check.covered
    return check.scope is None or check.scope == ingredient_id


def claim_current(ingredient: Ingredient, source_material: str) -> bool:
    """Whether a stored web claim still applies to the knowledge base as it is now: its ingredient
    (the current Ingredient row) is still eligible and still lists the claimed source. A claim the
    owner's later edit made outdated is neither shown nor exported. The one rule for the product
    page (`source_lines`) and the open-data export."""
    return is_eligible(ingredient) and source_material in ingredient.source_materials


def latest_checks(session: Session, barcode: str, ingredient_ids: Iterable[int]) -> dict[int, SourceCheck]:
    """The rule for which web claims count, in one place: for each ingredient id, the latest finished
    (status 'done') check of this product that covered it (`covers`: the ingredient is in the ids the
    check asked about). "Latest" is by created_at, then id. Only that check's claims are shown or
    exported for the ingredient; older claims are history. Ingredients no done check covered are left
    out. Running and failed checks never count."""
    wanted = set(ingredient_ids)
    if not wanted:
        return {}
    checks = session.scalars(
        select(SourceCheck)
        .where(SourceCheck.barcode == barcode, SourceCheck.status == "done")
        .order_by(SourceCheck.created_at.desc(), SourceCheck.id.desc())
    )
    latest: dict[int, SourceCheck] = {}
    for check in checks:
        for iid in wanted - latest.keys():
            if covers(check, iid):
                latest[iid] = check
        if len(latest) == len(wanted):
            break
    return latest


def _joinable(session: Session, barcode: str, ingredient_id: int | None) -> SourceCheck | None:
    """A running check this request can wait on: the running "all" check for an "all" request, or any
    running check that covers the one ingredient asked about."""
    running = session.scalars(
        select(SourceCheck)
        .where(SourceCheck.barcode == barcode, SourceCheck.status == "running")
        .order_by(SourceCheck.created_at, SourceCheck.id)
    )
    if ingredient_id is None:
        return next((c for c in running if c.scope is None), None)
    return next((c for c in running if covers(c, ingredient_id)), None)


def start_check(
    session: Session, settings: Settings, product: Product, ingredient_id: int | None, client_hash: str,
    now: datetime,
) -> tuple[int, bool]:
    """The check to show for this request (one ingredient the label leaves open, or None for all of
    them), and whether it is new (the caller then runs it).

    A new check asks only about ingredients whose line is `open`. Otherwise:
    - a running check the request can wait on is joined (`_joinable`);
    - one ingredient whose line is not open (web, closed, checked_none) gets the check behind it;
    - "all" with no open line is refused ("nothing_open"), with no row and no spend.
    """
    if product is None:
        raise CheckRefused("unknown_product")
    result = stored_result(product)
    open_ids = {x.ingredient_id for x in open_ingredients(result)} if result else set()
    if not open_ids or (ingredient_id is not None and ingredient_id not in open_ids):
        raise CheckRefused("bad_scope")
    joined = _joinable(session, product.barcode, ingredient_id)
    if joined is not None:
        return joined.id, False
    lines = _lines(session, product, result, now, settings.source_check_reuse_days)
    if ingredient_id is None:
        targets = [iid for iid, line in lines.items() if line.state == "open"]
        if not targets:
            raise CheckRefused("nothing_open")
    elif lines[ingredient_id].state != "open":
        return latest_checks(session, product.barcode, [ingredient_id])[ingredient_id].id, False
    else:
        targets = [ingredient_id]
    refuse_over_limits(
        session, SourceCheck, client_hash, now, settings.source_checks_per_client_per_day,
        settings.source_checks_per_day, settings.source_check_daily_usd,
    )
    check = SourceCheck(
        barcode=product.barcode, scope=ingredient_id, covered=targets, status="running", client_hash=client_hash,
        created_at=now, model=settings.source_check_model,
    )
    session.add(check)
    try:
        session.commit()
    except IntegrityError:  # someone started the same check a moment ago
        session.rollback()
        joined = _joinable(session, product.barcode, ingredient_id)
        if joined is None:
            raise
        return joined.id, False
    return check.id, True


def _flagged(session: Session, barcode: str, claims: list[SourceClaim], states: dict[str, str]) -> bool:
    """A claimed source points to an allergen our page shows as not found, or the label (as stored
    now) states a different source for that ingredient."""
    not_on_page = {k for k, s in states.items() if s == "not_found"}
    if any(source_keys(c.source_material) & not_on_page for c in claims):
        return True
    stated: dict[int, set[str]] = defaultdict(set)
    for iid, source in session.execute(
        select(ProductIngredientSource.ingredient_id, ProductIngredientSource.source_material).where(
            ProductIngredientSource.barcode == barcode,
            ProductIngredientSource.evidence == "label",
            ProductIngredientSource.matched.is_(True),
            ProductIngredientSource.ingredient_id.in_(sorted({c.ingredient_id for c in claims})),
        )
    ):
        stated[iid].add(source)
    return any(c.ingredient_id in stated and c.source_material not in stated[c.ingredient_id] for c in claims)


def flag_label_disagreements(session: Session, barcode: str, label_rows: Iterable[Mapping[str, Any]]) -> int:
    """Flag the checks a newly written label contradicts. `label_rows` are the product's label claim
    rows (as `sourcing.label_claims` gives them). For each ingredient the label now states (matched
    rows), its latest finished check (`latest_checks`) is flagged when it has a non-rejected web claim
    naming a source the label does not state. Never clears a flag; does not commit (the caller's
    transaction does). Returns how many checks it newly flagged."""
    stated: dict[int, set[str]] = defaultdict(set)
    for row in label_rows:
        if row.get("evidence") == "label" and row.get("matched"):
            stated[row["ingredient_id"]].add(row["source_material"])
    latest = latest_checks(session, barcode, stated)
    if not latest:
        return 0
    contradicted = {
        check_id
        for check_id, iid, source in session.execute(
            select(
                ProductIngredientSource.check_id,
                ProductIngredientSource.ingredient_id,
                ProductIngredientSource.source_material,
            ).where(
                ProductIngredientSource.barcode == barcode,
                ProductIngredientSource.evidence == "web",
                ProductIngredientSource.status != "rejected",
                ProductIngredientSource.check_id.in_(sorted({c.id for c in latest.values()})),
                ProductIngredientSource.ingredient_id.in_(sorted(latest)),
            )
        )
        if latest[iid].id == check_id and source not in stated[iid]
    }
    if not contradicted:
        return 0
    result = session.execute(
        update(SourceCheck)
        .where(SourceCheck.id.in_(sorted(contradicted)), SourceCheck.flagged.is_(False))
        .values(flagged=True)
    )
    return result.rowcount or 0


@tracing.traced(
    "source check",
    inputs=lambda check_id, agent: {"check_id": check_id},
    outputs=lambda result: result or {},
)
def _run(check_id: int, agent: Agent) -> dict | None:
    with session_scope() as session:
        check = session.get(SourceCheck, check_id)
        if check is None or check.status != "running":
            return None
        tz, barcode = check.created_at.tzinfo, check.barcode
        product = session.get(Product, barcode)
        result = stored_result(product) if product is not None else None
        # What it asks about: the ingredients it was started for that the label still leaves open.
        scope = [x for x in open_ingredients(result) if covers(check, x.ingredient_id)] if result else []
        check.covered = [x.ingredient_id for x in scope]
        if not scope:  # nothing left to ask about: fail before any paid call
            check.status, check.finished_at = "failed", datetime.now(tz)
            check.error = "unknown_product" if product is None else "nothing_open"
            return {"outcome": "failed", "error": check.error}
        tracing.note(thread_id=thread_key(barcode), scope=check.scope or "all")
        facts = ProductFacts(barcode, product.name, product.brand, product.ingredients_text, page_states(product))
    # The session is closed here: no pooled connection or open transaction while the agent searches.
    try:
        outcome = agent(facts, scope)
    except Exception as exc:  # the shopper sees "couldn't finish" and can retry
        log.warning("source check %s failed: %s", check_id, type(exc).__name__)
        finish(
            SourceCheck, check_id, tz, "failed", error=type(exc).__name__,
            cost_usd=money(getattr(exc, "cost_usd", 0.0)), searches=int(getattr(exc, "searches", 0) or 0),
        )
        return {"outcome": "failed", "error": type(exc).__name__}
    by_id = {x.ingredient_id: x for x in scope}
    # The agent is a parameter: keep only claims for an ingredient in scope naming one of its sources.
    claims = [
        c for c in outcome.claims
        if c.ingredient_id in by_id and c.source_material in by_id[c.ingredient_id].source_materials
    ]
    flagged = False

    def store(session: Session) -> None:
        nonlocal flagged
        flagged = _flagged(session, barcode, claims, facts.page_states)
        if flagged:
            session.execute(update(SourceCheck).where(SourceCheck.id == check_id).values(flagged=True))
        session.add_all(
            ProductIngredientSource(
                barcode=barcode, ingredient_id=c.ingredient_id, label_name=by_id[c.ingredient_id].label_name,
                source_material=c.source_material, matched=True, evidence="web", quote=c.quote, url=c.url,
                title=c.title, status="unreviewed", check_id=check_id, created_at=datetime.now(tz),
            )
            for c in claims
        )

    stored = finish(
        SourceCheck, check_id, tz, "done", then=store,
        searches=outcome.searches, cost_usd=money(outcome.cost_usd),
    )
    return {
        "outcome": "done" if stored else "finished after it was marked failed",
        "claims": len(claims) if stored else 0,
        "flagged": flagged,
        "searches": outcome.searches,
        "cost_usd": outcome.cost_usd,
    }


def run_check(check_id: int, agent: Agent) -> None:
    """Run one stored check to the end (done with its claims, or failed with none). Never raises."""
    try:
        _run(check_id, agent)
    except Exception:
        log.exception("source check %s crashed", check_id)


def launch(check_id: int, agent: Agent) -> None:
    threading.Thread(target=run_check, args=(check_id, agent), daemon=True, name=f"source-check-{check_id}").start()


def fail_stale(session: Session, now: datetime) -> int:
    """Source checks left running by a restart: mark them failed so their page stops waiting."""
    return _fail_stale(session, now, SourceCheck)


# -- owner review ------------------------------------------------------------------------------


def _unreviewed(session: Session, claim_id: int) -> ProductIngredientSource:
    claim = session.get(ProductIngredientSource, claim_id, with_for_update=True)
    if claim is None or claim.evidence != "web" or claim.status != "unreviewed":
        raise CheckRefused("already_reviewed")
    return claim


def approve_claim(session: Session, claim_id: int, now: datetime) -> None:
    claim = _unreviewed(session, claim_id)
    claim.status, claim.reviewed_at = "reviewed", now
    session.commit()


def reject_claim(session: Session, claim_id: int, note: str | None, now: datetime) -> None:
    claim = _unreviewed(session, claim_id)
    claim.status, claim.reviewed_at = "rejected", now
    claim.review_note = (note or "").strip()[:300] or None
    session.commit()


def approve_all(session: Session, check_id: int, now: datetime) -> int:
    """Approve every unreviewed claim of one check; returns how many."""
    result = session.execute(
        update(ProductIngredientSource)
        .where(
            ProductIngredientSource.check_id == check_id,
            ProductIngredientSource.evidence == "web",
            ProductIngredientSource.status == "unreviewed",
        )
        .values(status="reviewed", reviewed_at=now)
    )
    session.commit()
    return result.rowcount or 0


@dataclass(frozen=True)
class ReviewCheck:
    check: SourceCheck
    product: Product | None
    scope_name: str | None  # the one ingredient it was asked about; None for "all"
    claims: tuple[tuple[ProductIngredientSource, str], ...]  # each web claim with its ingredient's name
    unreviewed: int


def review_checks(session: Session, limit: int = 200) -> list[ReviewCheck]:
    """The admin review list: finished and failed checks (running ones are not shown, as on the
    allergen-check page), flagged first, then newest; each with its web claims in stored order."""
    rows = session.execute(
        select(SourceCheck, Product)
        .outerjoin(Product, Product.barcode == SourceCheck.barcode)
        .where(SourceCheck.status.in_(("done", "failed")))
        .order_by(SourceCheck.flagged.desc(), SourceCheck.created_at.desc(), SourceCheck.id.desc())
        .limit(limit)
    ).all()
    claims: dict[int, list[tuple[ProductIngredientSource, str]]] = defaultdict(list)
    if rows:
        for claim, name in session.execute(
            select(ProductIngredientSource, Ingredient.canonical_name)
            .join(Ingredient, Ingredient.id == ProductIngredientSource.ingredient_id)
            .where(
                ProductIngredientSource.evidence == "web",
                ProductIngredientSource.check_id.in_([c.id for c, _ in rows]),
            )
            .order_by(ProductIngredientSource.id)
        ):
            claims[claim.check_id].append((claim, name))
    scopes = {c.scope for c, _ in rows if c.scope is not None}
    names = dict(
        session.execute(select(Ingredient.id, Ingredient.canonical_name).where(Ingredient.id.in_(scopes))).all()
    ) if scopes else {}
    return [
        ReviewCheck(
            c, p, names.get(c.scope) if c.scope is not None else None, tuple(claims[c.id]),
            sum(1 for claim, _ in claims[c.id] if claim.status == "unreviewed"),
        )
        for c, p in rows
    ]


@dataclass(frozen=True)
class UnlistedSource:
    ingredient_id: int
    ingredient_name: str
    source_material: str
    products: int


def unlisted_sources(session: Session) -> list[UnlistedSource]:
    """Knowledge-base gaps: sources a label states that the ingredient's record doesn't list
    (label rows with matched = false), per (ingredient, source) with how many distinct products say
    so, most first. Products that are unreviewed shopper submissions (`submissions.visible_clause`)
    are left out."""
    products = func.count(distinct(ProductIngredientSource.barcode))
    rows = session.execute(
        select(ProductIngredientSource.ingredient_id, Ingredient.canonical_name,
               ProductIngredientSource.source_material, products)
        .join(Ingredient, Ingredient.id == ProductIngredientSource.ingredient_id)
        .join(Product, Product.barcode == ProductIngredientSource.barcode)
        .where(
            ProductIngredientSource.evidence == "label",
            ProductIngredientSource.matched.is_(False),
            visible_clause(),
        )
        .group_by(ProductIngredientSource.ingredient_id, Ingredient.canonical_name,
                  ProductIngredientSource.source_material)
        .order_by(products.desc(), Ingredient.canonical_name, ProductIngredientSource.source_material)
    ).all()
    return [UnlistedSource(*row) for row in rows]


# -- what each eligible ingredient shows -------------------------------------------------------


@dataclass(frozen=True)
class SourceLine:
    ingredient_id: int
    label_name: str
    state: Literal["label", "web", "open", "checked_none", "closed"]
    sources: tuple[str, ...]  # label: stated; web: claimed; else the possible ones
    claims: tuple[ProductIngredientSource, ...]  # web only, non-rejected
    reviewed: bool  # web: every shown claim is reviewed
    checked_on: date | None  # the day of the check the line reports (web, checked_none, closed)
    check_running_id: int | None  # a running check that covers this ingredient (not on label lines)


def source_lines(session: Session, product: Product, result: ScanResult, now: datetime) -> dict[int, SourceLine]:
    """One line per eligible ingredient of `result` (keyed by ingredient id, in label order). Claims
    for an ingredient that is not in `result` are never shown."""
    return _lines(session, product, result, now, get_settings().source_check_reuse_days)


def _lines(
    session: Session, product: Product, result: ScanResult, now: datetime, reuse_days: int
) -> dict[int, SourceLine]:
    eligible = _eligible(result)
    open_ids = [e.ingredient_id for e in eligible if not e.stated]
    latest = latest_checks(session, product.barcode, open_ids)
    rows: dict[tuple[int, int], list[ProductIngredientSource]] = defaultdict(list)
    if latest:
        for row in session.scalars(
            select(ProductIngredientSource)
            .where(
                ProductIngredientSource.barcode == product.barcode,
                ProductIngredientSource.evidence == "web",
                ProductIngredientSource.check_id.in_(sorted({c.id for c in latest.values()})),
                ProductIngredientSource.ingredient_id.in_(open_ids),
            )
            .order_by(ProductIngredientSource.id)
        ):
            rows[(row.check_id, row.ingredient_id)].append(row)
    if rows:  # web claims count only while the knowledge base still backs them (`claim_current`)
        current = {
            i.id: i for i in session.scalars(select(Ingredient).where(Ingredient.id.in_(sorted({k[1] for k in rows}))))
        }
        for (check_id, iid), found in rows.items():
            ing = current.get(iid)
            rows[(check_id, iid)] = [r for r in found if ing is not None and claim_current(ing, r.source_material)]
    running = session.scalars(
        select(SourceCheck)
        .where(SourceCheck.barcode == product.barcode, SourceCheck.status == "running")
        .order_by(SourceCheck.created_at, SourceCheck.id)
    ).all()
    since = now - timedelta(days=reuse_days)
    lines: dict[int, SourceLine] = {}
    for e in eligible:
        iid = e.ingredient_id
        if e.stated:
            lines[iid] = SourceLine(iid, e.label_name, "label", e.stated, (), False, None, None)
            continue
        running_id = next((c.id for c in running if covers(c, iid)), None)
        check = latest.get(iid)
        found = rows[(check.id, iid)] if check is not None else []  # outdated claims are left out
        shown = tuple(r for r in found if r.status != "rejected")
        # Nothing shown (none found, or all rejected) once the reuse window ends: open to ask again.
        if check is None or (not shown and check.created_at < since):
            lines[iid] = SourceLine(iid, e.label_name, "open", e.source_materials, (), False, None, running_id)
            continue
        day = (check.finished_at or check.created_at).date()
        if shown:
            sources = tuple(dict.fromkeys(r.source_material for r in shown))
            reviewed = all(r.status == "reviewed" for r in shown)
            lines[iid] = SourceLine(iid, e.label_name, "web", sources, shown, reviewed, day, running_id)
        else:  # all claims rejected, or none found, inside the reuse window
            state = "closed" if found else "checked_none"
            lines[iid] = SourceLine(iid, e.label_name, state, e.source_materials, (), False, day, running_id)
    return lines
