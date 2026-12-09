"""Public website: scan, result, recent scans, ingredient, definitions, scoring and open data.

Wiring: `create_app(deps_override=None, limiter=None)`. Tests pass a ready-made `ScanDeps`
(fakes) and a `RateLimiter`; in production both are built lazily on the first request, so
importing this module (or starting uvicorn) never needs settings, a model download or an API key.

Privacy: nothing about the visitor is stored. The client IP is read only to key the in-memory
rate limiter and is never logged or persisted. Run uvicorn with `--no-access-log` so the server
does not log it either.
"""

from __future__ import annotations

from urllib.parse import urlsplit

import os
import re
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import hashlib
import secrets

import httpx
from starlette.concurrency import run_in_threadpool
import markdown
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from ingredientsbuddy import growing, opendata
from ingredientsbuddy.allergens import allergen_label
from ingredientsbuddy.budget import Budget
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.submissions import visible_clause
from ingredientsbuddy.web.add import build_add_router
from ingredientsbuddy.embeddings import FastEmbedder
from ingredientsbuddy.knowledge import KnowledgeBase
from ingredientsbuddy.llm import ALLERGEN_KEYS, IngredientDraft, LLMUnavailable, Usage
from ingredientsbuddy.models import Ingredient, IngredientAlias, Product
from ingredientsbuddy.fdc import make_fdc_client
from ingredientsbuddy.nobarcode import is_nb_id
from ingredientsbuddy.off import OffClient, OffUnavailable, normalize_barcode, safe_image_url
from ingredientsbuddy.origins import RATING_HELP, RATING_LABELS, is_web_url, product_origins, top_crops
from ingredientsbuddy.products import mark_scanned
from ingredientsbuddy.references import verify_references
from ingredientsbuddy.research import api_key_env, production_research_llm
from ingredientsbuddy.scan import (
    NO_COMPARISON_NOTE,
    PROVISIONAL_NOTE,
    WITHHELD_NOTE,
    WITHHELD_UNRECOGNISED_NOTE,
    NotScorable,
    ScanDeps,
    ScanResult,
    has_cached_result,
    run_scan,
    score_anyway,
)
from ingredientsbuddy.scoring.engine import DEFAULT_RULES, load_rules
from ingredientsbuddy.scoring.nova import load_nova_markers
from ingredientsbuddy.allergen_check import CheckOutcome, make_check_client, run_web_check
from ingredientsbuddy.allergen_checks import (
    CheckRefused,
    fail_stale,
    latest_visible,
    launch,
    start_check,
)
from ingredientsbuddy import origin_checks, source_checks
from ingredientsbuddy.models import AllergenCheck, OriginCheck, SourceCheck
from ingredientsbuddy.origin_check import OriginOutcome, run_origin_check
from ingredientsbuddy.source_check import SourceOutcome, run_source_check
from ingredientsbuddy.source_checks import SourceLine
from ingredientsbuddy.score_requests import RequestRefused, open_request, request_scoring
from ingredientsbuddy.web.admin import build_admin_router
from ingredientsbuddy.web.forms import BodyTooLarge, capped_form
from ingredientsbuddy.web.ratelimit import RateLimiter

HERE = Path(__file__).parent
DEFINITIONS = HERE.parent / "content" / "definitions.md"
PAGE_SIZE = 30
OFF_ADD_URL = "https://world.openfoodfacts.org/cgi/product.pl?type=search_or_add&code={code}"

# Meanings and examples from the design doc ("The scoring model").
LADDER = {
    1: ("Unchanged", "water, fresh fruit and vegetables, eggs, milk"),
    2: (
        "Physically changed (milled, pressed, dried, fermented, cooked)",
        "whole wheat flour, yeast, salt, cold-pressed oil, cheese",
    ),
    3: ("Extracted or refined", "sugar, starch, protein isolates, refined oils"),
    4: (
        "Chemically modified",
        "modified starch, hydrogenated or interesterified fats, maltodextrin",
    ),
    5: (
        "Synthesised (made from scratch in a lab, no close natural counterpart in that form)",
        "artificial sweeteners, synthetic colors, polysorbate emulsifiers",
    ),
}


class UnavailableLLM:
    """Used when the research model's API key is unset: every call fails, so scans show 'pending research'."""

    def __init__(self, key_var: str = "the research model's API key") -> None:
        self.message = f"{key_var} is not set"

    def research(self, name: str) -> tuple[IngredientDraft | None, Usage]:
        raise LLMUnavailable(self.message)

    def same_ingredient(self, a: str, b: str) -> tuple[bool, Usage]:
        raise LLMUnavailable(self.message)


def default_llm(settings: Any) -> Any:
    """The scan path's research client (Settings.research_model), or UnavailableLLM without its key.

    One attempt, cut off after Settings.scan_llm_timeout_s: a slow model must not hold a visitor's
    request, and its pooled DB connection, for minutes. retry-pending and seeding build their own
    clients with the long timeout.
    """
    key_var = api_key_env(settings.research_model)
    if not os.environ.get(key_var):
        return UnavailableLLM(key_var)
    return production_research_llm(settings, timeout=settings.scan_llm_timeout_s, max_retries=0)


# Notes about the score itself: shown in the scorebox next to SAS (Ruling R32).
SCORE_NOTES = frozenset({PROVISIONAL_NOTE, WITHHELD_NOTE, WITHHELD_UNRECOGNISED_NOTE})


def build_default_deps() -> ScanDeps:
    """One shared embedder (lazy) and HTTP clients; a fresh KnowledgeBase for every call."""
    settings = get_settings()
    off_http = httpx.Client(timeout=10.0)
    verify_http = httpx.Client(timeout=5.0)
    embedder = FastEmbedder()
    llm = default_llm(settings)
    rules = load_rules()

    def kb_factory(session: Session) -> KnowledgeBase:
        return KnowledgeBase(
            session,
            embedder,
            llm,
            Budget(session, settings, own_session=False),  # spend commits with the draft
            settings,
            verifier=lambda refs: verify_references(refs, verify_http),
            rules=rules,
        )

    return ScanDeps(
        off=OffClient(settings, off_http),
        kb_factory=kb_factory,
        rules=rules,
        markers=load_nova_markers(),
        fdc=make_fdc_client(settings, off_http),
    )


def _fmt_num(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _fmt_date(d: datetime) -> str:
    return f"{d:%b} {d.day}, {d.year}"


def _or_list(items: Any) -> str:
    """"corn, wheat, potato or tapioca"."""
    items = list(items)
    return ", ".join(items[:-1]) + " or " + items[-1] if len(items) > 1 else "".join(items)


def _site(claim: Any) -> str:
    """The site a web claim's page is on ("brandx.com"), or its title when the url is no web link."""
    host = urlsplit(claim.url).hostname if is_web_url(claim.url) else None
    return host.removeprefix("www.") if host else (claim.title or "a web page")


def client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else "unknown"


def allergen_groups(result: ScanResult) -> dict[str, Any]:
    rows = result.allergens.results
    return {
        "contains": [r for r in rows if r.state == "contains"],
        "may": [r for r in rows if r.state == "may_contain"],
        "not_found": [r for r in rows if r.state == "not_found"],
        "unchecked": result.allergens.unchecked,
    }


def create_app(
    deps_override: ScanDeps | None = None,
    limiter: RateLimiter | None = None,
    label_client: Any = None,
    label_budget: Callable[[Session], Any] | None = None,
    check_agent: Callable[..., CheckOutcome] | None = None,
    check_launcher: Callable[[int, Callable[..., CheckOutcome]], None] | None = None,
    source_agent: Callable[..., SourceOutcome] | None = None,
    source_launcher: Callable[[int, Callable[..., SourceOutcome]], None] | None = None,
    origin_agent: Callable[..., OriginOutcome] | None = None,
    origin_launcher: Callable[[int, Callable[..., OriginOutcome]], None] | None = None,
) -> FastAPI:
    """`label_client` / `label_budget` replace the label reader's Anthropic client and daily budget
    (tests pass fakes); by default the reader builds its own client and uses the shared Budget.
    `check_agent(facts, scope)` / `check_launcher(check_id, agent)` replace the allergen web check's
    agent and its background thread (tests run checks synchronously with a fake agent);
    `source_agent` / `source_launcher` do the same for the ingredient source web check, and
    `origin_agent` / `origin_launcher` for the origin web check."""
    app = FastAPI(title="IngredientsBuddy", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["num"] = _fmt_num
    templates.env.filters["date"] = _fmt_date
    templates.env.filters["allergen_label"] = allergen_label
    templates.env.filters["or_list"] = _or_list
    templates.env.filters["site"] = _site
    templates.env.tests["web_url"] = is_web_url
    templates.env.tests["nb"] = is_nb_id  # {% if r.barcode is nb %}: a product with no barcode
    templates.env.globals["rating_labels"] = RATING_LABELS
    templates.env.globals["rating_help"] = RATING_HELP

    lock = threading.Lock()
    state: dict[str, Any] = {"deps": deps_override, "limiter": limiter}

    def get_deps() -> ScanDeps:
        with lock:
            if state["deps"] is None:
                state["deps"] = build_default_deps()
            return state["deps"]

    def request_limiter() -> tuple[RateLimiter, bytes]:
        """"Score it anyway" requests per shopper per day, and the salt for their client hash."""
        with lock:
            if "requests" not in state:
                settings = get_settings()
                state["requests"] = RateLimiter(settings.score_requests_per_day, window_s=86400)
                state["salt"] = (settings.draft_secret or "").encode() or secrets.token_bytes(32)
            return state["requests"], state["salt"]

    def client_hash(request: Request) -> str:
        """Salted hash of the client key: limits and stored rows never hold a raw IP."""
        _, salt = request_limiter()
        return hashlib.sha256(salt + client_key(request).encode()).hexdigest()

    def check_client() -> Any:
        """The web checks' shared Anthropic client, built on first use."""
        with lock:
            if "check_client" not in state:
                state["check_client"] = make_check_client(get_settings())
            return state["check_client"]

    def default_check_agent(facts: Any, scope: list[str]) -> CheckOutcome:
        return run_web_check(check_client(), get_settings(), facts, scope)

    def default_source_agent(facts: Any, scope: list[Any]) -> SourceOutcome:
        return run_source_check(check_client(), get_settings(), facts, scope)

    def default_origin_agent(facts: Any, scope: list[Any]) -> OriginOutcome:
        return run_origin_check(check_client(), get_settings(), facts, scope)

    agent_fn = check_agent or default_check_agent
    launcher_fn = check_launcher or launch
    source_agent_fn = source_agent or default_source_agent
    source_launcher_fn = source_launcher or source_checks.launch
    origin_agent_fn = origin_agent or default_origin_agent
    origin_launcher_fn = origin_launcher or origin_checks.launch

    def get_limiter() -> RateLimiter:
        with lock:
            if state["limiter"] is None:
                state["limiter"] = RateLimiter(get_settings().scan_rate_per_minute)
            return state["limiter"]

    def page(request: Request, name: str, status: int = 200, **ctx: Any) -> HTMLResponse:
        return templates.TemplateResponse(request, name, ctx, status_code=status)

    app.include_router(build_admin_router(get_deps, page))
    app.include_router(build_add_router(get_deps, page, client_key, label_client, label_budget))

    @app.middleware("http")
    async def headers(request: Request, call_next: Callable) -> Any:
        response = await call_next(request)
        response.headers["Permissions-Policy"] = "camera=(self)"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        # No framing anywhere (the admin Save button must not be clickjackable). Only frame-ancestors:
        # a fuller CSP could break the barcode scanner's wasm and camera.
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        # HSTS only for the real site over https: sent for localhost it would pin every local port
        # to https in the browser for a year. Behind Caddy the request scheme is http, so the
        # forwarded scheme and the configured site host decide.
        settings = get_settings()
        scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
        site_host = urlsplit(settings.site_url).hostname if settings.site_url else None
        if scheme == "https" and site_host and request.url.hostname == site_host and site_host != "localhost":
            response.headers["Strict-Transport-Security"] = f"max-age={settings.hsts_max_age_s}"
        if request.url.path.startswith("/admin"):
            response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return response

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        return page(request, "home.html")

    @app.get("/scan")
    def scan_form(code: str = "") -> RedirectResponse:
        """Where every scan lands (camera and typed number). Only this route moves a product we
        already have up Recent scans; opening /p/<code> directly is a view and leaves the order."""
        code = code.strip()
        if not code:
            return RedirectResponse("/", status_code=303)
        with session_scope() as session:
            mark_scanned(session, code, datetime.now(UTC))
        return RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)

    @app.get("/p/{code}", response_class=HTMLResponse)
    def product_page(request: Request, code: str, anyway: int = Query(0)) -> HTMLResponse:
        deps = get_deps()
        now = datetime.now(UTC)
        try:
            normalize_barcode(code)
        except ValueError:  # junk never costs a rate-limit slot
            return page(
                request, "not_scorable.html", reason="invalid_barcode", code=code, add_url=""
            )
        with session_scope() as session:
            if not has_cached_result(session, deps, code, now) and not get_limiter().allow(
                client_key(request)
            ):
                return page(request, "too_many.html", status=429)
            try:
                result = run_scan(session, deps, code, now, scanned=False)
            except OffUnavailable:
                return page(request, "off_down.html", status=503)
            if (
                anyway
                and isinstance(result, NotScorable)
                and result.reason == "not_food"
                and open_request(session, result.barcode) is not None
            ):
                provisional = score_anyway(session, deps, result.barcode)
                if provisional is not None:
                    return result_page(request, provisional, deps, score_anyway_pending=True)
        if isinstance(result, NotScorable) and is_nb_id(code):
            return page(request, "missing.html", status=404)  # no-barcode ids exist only once saved
        if isinstance(result, NotScorable):
            digits = re.sub(r"\D", "", result.barcode)
            return page(
                request,
                "not_scorable.html",
                reason=result.reason,
                code=result.barcode,
                add_url=OFF_ADD_URL.format(code=quote(digits, safe="")),
                usda_checked=deps.fdc is not None,
            )
        return result_page(request, result, deps)

    def source_view(
        session: Session, product: Product | None, result: ScanResult | None, now: datetime
    ) -> dict[str, Any]:
        """Template context for source lines: `source_lines` by ingredient id, `source_note` (ids whose
        web line adds that it doesn't change the allergen list) and whether checks can be started.
        Sweeps stale source checks first (one UPDATE, only when an ingredient is left open), so a
        crashed check's button comes back on the product page too."""
        if product and result and source_checks.open_ingredients(result):
            source_checks.fail_stale(session, now)
        lines = source_checks.source_lines(session, product, result, now) if product and result else {}
        return {
            "source_lines": lines,
            "source_note": source_checks.allergen_bearing(result) if lines else set(),
            "source_checks_on": get_settings().source_checks_per_day > 0,
        }

    def first_listing(result: ScanResult, lines: dict[int, SourceLine]) -> dict[int, SourceLine]:
        """Each source line keyed by the index of its ingredient's first listing in `result.items`."""
        at: dict[int, int] = {}
        for i, item in enumerate(result.items):
            if item.info.id in lines:
                at.setdefault(item.info.id, i)
        return {i: lines[iid] for iid, i in at.items()}

    def result_page(request: Request, result: ScanResult, deps: ScanDeps, **extra: Any) -> HTMLResponse:
        with session_scope() as session:  # rendered inside: source lines hold loaded rows
            latest = latest_visible(session, result.barcode)
            check = check_view(latest) if latest is not None else None
            # A provisional "score it anyway" result is not stored: a check needs a stored result, so
            # that page shows no source lines (and no buttons) at all.
            product = None if extra.get("score_anyway_pending") else session.get(Product, result.barcode)
            now = datetime.now(UTC)
            sources = source_view(session, product, result, now)
            lines = sources["source_lines"]
            # Computed per render from the product's columns, its origin claims and the growing table;
            # never stored. A crashed origin check is swept first, so its button comes back.
            if product and not origin_checks_off():
                origin_checks.fail_stale(session, now)
            origins = product_origins(session, product, result, now, lines) if product else None
            return page(
                request,
                "result.html",
                r=result,
                image=safe_image_url(result.image_url),
                rules=deps.rules,
                calc={
                    "total": sum(points for _, points in result.score.contributions),
                    "known_weight": sum(i.weight for i in result.items if i.info.step is not None),
                },
                groups=allergen_groups(result),
                # R32: the score's own notes sit in the scorebox, the rest at the bottom.
                score_notes=[n for n in result.notes if n in SCORE_NOTES],
                notes=[n for n in result.notes if n != NO_COMPARISON_NOTE and n not in SCORE_NOTES],
                no_comparison=NO_COMPARISON_NOTE in result.notes,
                no_comparison_note=NO_COMPARISON_NOTE,
                check=check,
                allergen_keys=[(k, allergen_label(k)) for k in ALLERGEN_KEYS],
                source_at=first_listing(result, lines),
                source_open=sum(1 for x in lines.values() if x.state == "open" and x.check_running_id is None),
                origins=origins,
                **sources,
                **extra,
            )

    def check_view(check: AllergenCheck) -> dict[str, Any]:
        outcome = CheckOutcome.from_json(check.result_json or {})
        return {
            "id": check.id,
            "barcode": check.barcode,
            "scope": check.scope,
            "status": check.status,
            "created_at": check.created_at,
            "outcome": outcome,
            "url": f"/p/{quote(check.barcode, safe='')}/allergen-check/{check.id}",
        }

    @app.post("/p/{code}/allergen-check")
    async def allergen_check_start(request: Request, code: str) -> Any:
        try:
            raw = await capped_form(request, 2048, max_fields=5)
        except BodyTooLarge:
            return RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        allergen = raw.get("allergen")
        scope = allergen.strip() if isinstance(allergen, str) and allergen.strip() else None
        return await run_in_threadpool(_allergen_check_start, request, code, scope)

    def _allergen_check_start(request: Request, code: str, scope: str | None) -> Any:
        back = RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        try:
            normalize_barcode(code)
        except ValueError:
            return back
        now = datetime.now(UTC)
        with session_scope() as session:
            fail_stale(session, now)
            try:
                check, new = start_check(session, code, scope, client_hash(request), now)
            except CheckRefused as refused:
                if refused.reason in ("unknown_product", "bad_scope"):
                    return back
                return page(request, "too_many.html", status=429, checks=refused.reason)
            check_id = check.id
        if new:
            launcher_fn(check_id, agent_fn)
        return RedirectResponse(f"/p/{quote(code, safe='')}/allergen-check/{check_id}", status_code=303)

    @app.get("/p/{code}/allergen-check/{check_id}", response_class=HTMLResponse)
    def allergen_check_page(request: Request, code: str, check_id: int) -> HTMLResponse:
        now = datetime.now(UTC)
        with session_scope() as session:
            fail_stale(session, now)
            check = session.get(AllergenCheck, check_id)
            if check is None or check.barcode != code or check.status == "rejected":
                return page(request, "missing.html", status=404)
            product = session.get(Product, check.barcode)
            view = check_view(check)
            elapsed = int((now - check.created_at).total_seconds()) if check.created_at else 0
            name = (product.name if product else None) or check.barcode
        return page(request, "allergen_check.html", c=view, product_name=name, elapsed=max(0, elapsed))

    def source_checks_off() -> bool:
        """Off until evaluated: with no daily source checks allowed, none can be started."""
        return get_settings().source_checks_per_day <= 0

    @app.post("/p/{code}/source-check")
    async def source_check_start(request: Request, code: str) -> Any:
        if source_checks_off():
            return page(request, "missing.html", status=404)
        try:
            raw = await capped_form(request, 2048, max_fields=5)
        except BodyTooLarge:
            return RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        ingredient = raw.get("ingredient")
        value = ingredient.strip() if isinstance(ingredient, str) else ""
        return await run_in_threadpool(_source_check_start, request, code, value)

    def _source_check_start(request: Request, code: str, value: str) -> Any:
        back = RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        bad = PlainTextResponse("That ingredient's source can't be checked.", status_code=400)
        try:
            normalize_barcode(code)
        except ValueError:
            return back
        try:
            scope = int(value) if value else None  # empty: all open ingredients
        except ValueError:
            return bad
        now = datetime.now(UTC)
        with session_scope() as session:
            source_checks.fail_stale(session, now)
            try:
                check_id, new = source_checks.start_check(
                    session, get_settings(), session.get(Product, code), scope, client_hash(request), now
                )
            except CheckRefused as refused:
                if refused.reason in ("unknown_product", "nothing_open"):  # nothing open: the page shows why
                    return back
                if refused.reason == "bad_scope":
                    return bad
                return page(request, "too_many.html", status=429, checks=refused.reason, what="web source checks")
        if new:
            source_launcher_fn(check_id, source_agent_fn)
        return RedirectResponse(f"/p/{quote(code, safe='')}/source-check/{check_id}", status_code=303)

    @app.get("/p/{code}/source-check/{check_id}", response_class=HTMLResponse)
    def source_check_page(request: Request, code: str, check_id: int) -> HTMLResponse:
        now = datetime.now(UTC)
        with session_scope() as session:  # rendered inside: source lines hold loaded rows
            source_checks.fail_stale(session, now)
            check = session.get(SourceCheck, check_id)
            if check is None or check.barcode != code:
                return page(request, "missing.html", status=404)
            product = session.get(Product, check.barcode)
            sources = source_view(
                session, product, source_checks.stored_result(product) if product else None, now
            )
            # The ingredients it covered (asked about); label lines are never part of a check.
            covered = [
                x for x in sources["source_lines"].values()
                if x.state != "label" and source_checks.covers(check, x.ingredient_id)
            ]
            sources["source_note"] = set()  # no allergen list "above" here: the page says it once instead
            elapsed = int((now - check.created_at).total_seconds()) if check.created_at else 0
            return page(
                request,
                "source_check.html",
                c=check,
                lines=covered,
                product_name=(product.name if product else None) or check.barcode,
                elapsed=max(0, elapsed),
                **sources,
            )

    def origin_checks_off() -> bool:
        """Off until evaluated: with no daily origin checks allowed, none can be started."""
        return get_settings().origin_checks_per_day <= 0

    @app.post("/p/{code}/origin-check")
    async def origin_check_start(request: Request, code: str) -> Any:
        if origin_checks_off():
            return page(request, "missing.html", status=404)
        try:
            await capped_form(request, 2048, max_fields=5)  # no fields: the whole product is the scope
        except BodyTooLarge:
            return RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        return await run_in_threadpool(_origin_check_start, request, code)

    def _origin_check_start(request: Request, code: str) -> Any:
        back = RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        try:
            normalize_barcode(code)
        except ValueError:
            return back
        now = datetime.now(UTC)
        with session_scope() as session:
            origin_checks.fail_stale(session, now)
            try:
                check_id, new = origin_checks.start_check(
                    session, get_settings(), session.get(Product, code), client_hash(request), now
                )
            except CheckRefused as refused:
                if refused.reason in ("unknown_product", "bad_scope"):
                    return back
                return page(request, "too_many.html", status=429, checks=refused.reason, what="origin web checks")
        if new:
            origin_launcher_fn(check_id, origin_agent_fn)
        return RedirectResponse(f"/p/{quote(code, safe='')}/origin-check/{check_id}", status_code=303)

    @app.get("/p/{code}/origin-check/{check_id}", response_class=HTMLResponse)
    def origin_check_page(request: Request, code: str, check_id: int) -> HTMLResponse:
        if origin_checks_off():
            return page(request, "missing.html", status=404)
        now = datetime.now(UTC)
        with session_scope() as session:  # rendered inside: the section holds loaded rows
            origin_checks.fail_stale(session, now)
            check = session.get(OriginCheck, check_id)
            if check is None or check.barcode != code:
                return page(request, "missing.html", status=404)
            product = session.get(Product, check.barcode)
            origins = None
            if product is not None and check.status == "done":
                origins = product_origins(session, product, source_checks.stored_result(product), now)
            elapsed = int((now - check.created_at).total_seconds()) if check.created_at else 0
            return page(
                request,
                "origin_check.html",
                c=check,
                origins=origins,
                product_name=(product.name if product else None) or check.barcode,
                elapsed=max(0, elapsed),
            )

    @app.post("/p/{code}/score-anyway")
    async def score_anyway_request(request: Request, code: str) -> Any:
        try:
            raw = await capped_form(request, 4096, max_fields=5)
        except BodyTooLarge:
            return RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        note = raw.get("note")
        return await run_in_threadpool(
            _score_anyway_request, request, code, note if isinstance(note, str) else ""
        )

    def _score_anyway_request(request: Request, code: str, note: str) -> Any:
        back = RedirectResponse(f"/p/{quote(code, safe='')}", status_code=303)
        try:
            normalize_barcode(code)
        except ValueError:
            return back
        limiter, _ = request_limiter()
        client = client_hash(request)
        if not limiter.allow(client):
            return page(request, "too_many.html", status=429, requests=True)
        with session_scope() as session:
            try:
                request_scoring(session, code, note, client, datetime.now(UTC))
            except RequestRefused:
                return back
        return RedirectResponse(f"/p/{quote(code, safe='')}?anyway=1", status_code=303)

    @app.get("/recent", response_class=HTMLResponse)
    def recent(request: Request, page_no: int = Query(1, alias="page")) -> HTMLResponse:
        page_no = max(1, page_no)
        with session_scope() as session:
            rows = session.scalars(
                select(Product)
                .where(Product.result.is_not(None), visible_clause())
                .order_by(Product.last_scanned_at.desc().nulls_last(), Product.barcode)
                .limit(PAGE_SIZE + 1)
                .offset((page_no - 1) * PAGE_SIZE)
            ).all()
            cards = [
                {
                    "barcode": p.barcode,
                    "name": p.name or p.barcode,
                    "brand": p.brand,
                    "score": (p.result or {}).get("score", {}).get("score"),
                    "nova": (p.result or {}).get("nova"),
                    "estimated": (p.result or {}).get("nova_estimated"),
                }
                for p in rows[:PAGE_SIZE]
            ]
        return page(
            request, "recent.html", cards=cards, page_no=page_no, has_next=len(rows) > PAGE_SIZE
        )

    @app.get("/ingredient/{ingredient_id}", response_class=HTMLResponse)
    def ingredient(request: Request, ingredient_id: int) -> HTMLResponse:
        with session_scope() as session:
            ing = session.get(Ingredient, ingredient_id)
            if ing is None:
                return page(request, "missing.html", status=404)
            aliases = session.scalars(
                select(IngredientAlias.name)
                .where(IngredientAlias.ingredient_id == ingredient_id)
                .order_by(IngredientAlias.name)
            ).all()
            return page(request, "ingredient.html", ing=ing, aliases=list(aliases), ladder=LADDER)

    @app.get("/definitions", response_class=HTMLResponse)
    def definitions(request: Request) -> HTMLResponse:
        md = markdown.Markdown(extensions=["toc"], extension_configs={"toc": {"toc_depth": "2"}})
        body = md.convert(DEFINITIONS.read_text(encoding="utf-8"))
        return page(request, "definitions.html", body=body, toc=md.toc_tokens)

    @app.get("/how-we-score", response_class=HTMLResponse)
    def how_we_score(request: Request) -> HTMLResponse:
        rules = get_deps().rules
        t = rules.thresholds
        bands = [(f"below {_fmt_num(t[0])}", 1)]
        for i, (lo, hi) in enumerate(zip(t, t[1:], strict=False)):
            bands.append((f"{_fmt_num(lo)} to below {_fmt_num(hi)}", i + 2))
        bands.append((f"{_fmt_num(t[-1])} or more", len(t) + 1))
        return page(request, "how_we_score.html", rules=rules, ladder=LADDER, bands=bands)

    @app.get("/where-it-comes-from", response_class=HTMLResponse)
    def where_it_comes_from(request: Request) -> HTMLResponse:
        with session_scope() as session:
            top = top_crops(session)
        return page(
            request, "where_it_comes_from.html", top=top, labels=RATING_LABELS, help=RATING_HELP,
            growing_draft=growing.DRAFT,
        )

    @app.get("/open-data", response_class=HTMLResponse)
    def open_data(request: Request) -> HTMLResponse:
        return page(
            request,
            "open_data.html",
            rules_version=get_deps().rules.version,
            zip_name=opendata.ZIP_NAME,
            exported=opendata.export_date(opendata.DEFAULT_OUT_DIR / opendata.ZIP_NAME),
            growing_draft=growing.DRAFT,
        )

    @app.get("/open-data/rules.yaml")
    def open_rules() -> PlainTextResponse:
        return PlainTextResponse(
            DEFAULT_RULES.read_text(encoding="utf-8"), media_type="text/yaml; charset=utf-8"
        )

    @app.get("/open-data/ingredients.json")
    def open_ingredients() -> JSONResponse:
        with session_scope() as session:
            data = opendata.serialize_ingredients(session)
        return JSONResponse(
            {
                "license": "ODbL 1.0",
                "rules_version": get_deps().rules.version,
                "generated_at": datetime.now(UTC).isoformat(),
                "ingredients": data,
            }
        )

    @app.get("/open-data/category-averages.json")
    def open_categories() -> JSONResponse:
        with session_scope() as session:
            data = opendata.serialize_category_averages(session)
        return JSONResponse(
            {"license": "ODbL 1.0", "generated_at": datetime.now(UTC).isoformat(), "categories": data}
        )

    @app.get("/healthz")
    def healthz() -> dict[str, bool]:
        return {"ok": True}

    return app


app = create_app()
