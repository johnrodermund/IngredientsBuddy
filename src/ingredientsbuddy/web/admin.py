"""Private admin pages: review AI-researched ingredients, edit them, see wanted barcodes.

Auth is HTTP Basic (user "admin", password `Settings.admin_password`). Because browsers resend
Basic credentials automatically, the edit form carries a per-process random CSRF token that the
POST must echo back. Nothing here shows visitor data (none is stored).
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from sqlalchemy import delete, func, select

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.allergens import allergen_key
from ingredientsbuddy.llm import ALLERGEN_KEYS, PRIMARY_FUNCTIONS
from ingredientsbuddy.models import Ingredient, IngredientAlias, WantedBarcode
from ingredientsbuddy.parsing import normalize_name
from ingredientsbuddy.references import is_code_built_ecfr
from ingredientsbuddy.scan import ScanDeps, rescore_products_with

STATUSES = ("ai", "pending_research", "reviewed")
STATUS_LABELS = {"ai": "AI-researched", "pending_research": "Pending research", "reviewed": "Reviewed"}
ROLES = ("functional", "cosmetic")
# Review-list filters: query value -> (review_note prefix written by research.DualResearchLLM, label).
REVIEW_KINDS = {
    "allergens": ("allergens:", "Allergen disagreements"),
    "step": ("step:", "Step disagreements"),
    "role": ("role:", "Role disagreements"),
    "source": ("source unclear:", "Source-unclear disagreements"),
}
# Third part of a reference line marking a code-built eCFR link the checker could not open.
UNCHECKED_NOTE = "link not checked"
_basic = HTTPBasic(auto_error=False)


def _same(a: str, b: str) -> bool:
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def require_admin(credentials: Annotated[HTTPBasicCredentials | None, Depends(_basic)]) -> None:
    password = get_settings().admin_password
    # Evaluate both comparisons so timing does not reveal which one failed.
    user_ok = bool(password) and credentials is not None and _same(credentials.username, "admin")
    pass_ok = credentials is not None and _same(credentials.password, password)
    if not (user_ok and pass_ok):
        raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": 'Basic realm="admin"'})


def _lines(raw: str) -> list[str]:
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_references(raw: str) -> list[dict[str, str]]:
    refs = []
    for line in _lines(raw):
        title, sep, rest = (part.strip() for part in line.partition("|"))
        url, _, note = (part.strip() for part in rest.partition("|"))
        if not sep or not title or not url:
            raise ValueError(f'Reference "{line}" must look like: title | https://url')
        if not url.startswith("https://"):
            raise ValueError(f'Reference URL for "{title}" must start with https://')
        if note and note != UNCHECKED_NOTE:
            raise ValueError(f'The only note a reference may carry is "{UNCHECKED_NOTE}"')
        if note and not is_code_built_ecfr(url):
            raise ValueError(f'"{UNCHECKED_NOTE}" is only for eCFR section links (https://www.ecfr.gov/current/title-21/section-N.N)')
        ref = {"title": title, "url": url}
        if note:
            ref["check"] = "unverified-structural"
        refs.append(ref)
    return refs


def _unknown_allergen(raw: str) -> str | None:
    """The first comma-separated term that does not normalise to one of the 11 keys (allergen_key)."""
    return next((t for t in _csv(raw) if allergen_key(t) not in ALLERGEN_KEYS), None)


def _allergen_keys(raw: str) -> list[str]:
    """The terms as the 11 keys ("Tree Nuts" -> "tree_nuts", "soy" -> "soybeans"), deduped in order."""
    return list(dict.fromkeys(allergen_key(t) for t in _csv(raw)))


def _reference_line(ref: dict[str, str]) -> str:
    line = f"{ref['title']} | {ref['url']}"
    return line + f" | {UNCHECKED_NOTE}" if ref.get("check") == "unverified-structural" else line


def _form_from_ingredient(ing: Ingredient, aliases: list[str]) -> dict[str, Any]:
    return {
        "short_label": ing.short_label or "",
        "step": "" if ing.step is None else str(ing.step),
        "default_role": ing.default_role or "",
        "primary_function": ing.primary_function or "",
        "step_reason": ing.step_reason or "",
        "description": ing.description or "",
        "source_materials": ", ".join(ing.source_materials or []),
        "allergens": ", ".join(ing.allergens or []),
        "allergens_possible": ", ".join(ing.allergens_possible or []),
        "source_unclear": bool(ing.source_unclear),
        "aliases": "\n".join(aliases),
        "references": "\n".join(_reference_line(r) for r in ing.references or []),
        "reviewed": False,
    }


def build_admin_router(
    get_deps: Callable[[], ScanDeps], page: Callable[..., HTMLResponse]
) -> APIRouter:
    router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
    csrf_token = secrets.token_urlsafe(32)

    def edit_page(
        request: Request, ing: Ingredient, form: dict[str, Any], status: int = 200, **ctx: Any
    ) -> HTMLResponse:
        return page(
            request,
            "admin/ingredient_edit.html",
            status=status,
            ing=ing,
            f=form,
            csrf=csrf_token,
            roles=ROLES,
            functions=PRIMARY_FUNCTIONS,
            **ctx,
        )

    def _disagreed_on(kind: str):
        """Rows whose review note records a disagreement of this kind (notes are '; '-joined 'kind: ...')."""
        prefix = REVIEW_KINDS[kind][0]
        return Ingredient.needs_review & (
            Ingredient.review_note.startswith(prefix, autoescape=True)
            | Ingredient.review_note.contains("; " + prefix, autoescape=True)
        )

    @router.get("", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        with session_scope() as session:
            counts = dict(
                session.execute(
                    select(Ingredient.status, func.count()).group_by(Ingredient.status)
                ).all()
            )
            wanted = session.scalar(select(func.count()).select_from(WantedBarcode)) or 0
            review = session.scalar(
                select(func.count()).select_from(Ingredient).where(Ingredient.needs_review)
            ) or 0
            allergen_review = session.scalar(
                select(func.count()).select_from(Ingredient).where(_disagreed_on("allergens"))
            ) or 0
        rows = [(s, STATUS_LABELS[s], counts.get(s, 0)) for s in STATUSES]
        return page(
            request, "admin/index.html", rows=rows, wanted=wanted, review=review,
            allergen_review=allergen_review,
        )

    @router.get("/ingredients", response_class=HTMLResponse)
    def ingredients(request: Request, status: str = Query(""), review: str = Query("")) -> HTMLResponse:
        # Rows the seeding models disagreed on come first, then everything not yet reviewed.
        query = select(Ingredient).order_by(
            Ingredient.needs_review.desc(),
            (Ingredient.status == "reviewed"),
            Ingredient.times_seen.desc(),
            Ingredient.id,
        )
        if status in STATUSES:
            query = query.where(Ingredient.status == status)
        if review in REVIEW_KINDS:
            query = query.where(_disagreed_on(review))
        elif review:
            query = query.where(Ingredient.needs_review)
        with session_scope() as session:
            rows = session.scalars(query).all()
            return page(
                request,
                "admin/ingredients.html",
                rows=rows,
                selected=status if status in STATUSES else "",
                review=bool(review),
                review_kind=REVIEW_KINDS[review][1] if review in REVIEW_KINDS else "",
                review_kinds=[(k, v[1]) for k, v in REVIEW_KINDS.items()],
                statuses=[(s, STATUS_LABELS[s]) for s in STATUSES],
            )

    @router.get("/wanted", response_class=HTMLResponse)
    def wanted(request: Request) -> HTMLResponse:
        with session_scope() as session:
            rows = session.scalars(
                select(WantedBarcode).order_by(
                    WantedBarcode.times_requested.desc(), WantedBarcode.barcode
                )
            ).all()
            return page(request, "admin/wanted.html", rows=rows)

    @router.get("/ingredients/{ingredient_id}", response_class=HTMLResponse)
    def edit(request: Request, ingredient_id: int, rescored: int | None = None) -> HTMLResponse:
        with session_scope() as session:
            ing = session.get(Ingredient, ingredient_id)
            if ing is None:
                return page(request, "missing.html", status=404)
            aliases = list(
                session.scalars(
                    select(IngredientAlias.name)
                    .where(IngredientAlias.ingredient_id == ingredient_id)
                    .order_by(IngredientAlias.name)
                )
            )
            return edit_page(
                request, ing, _form_from_ingredient(ing, aliases), rescored=rescored, error=None
            )

    @router.post("/ingredients/{ingredient_id}", response_class=HTMLResponse)
    def save(
        request: Request,
        ingredient_id: int,
        csrf: Annotated[str, Form()] = "",
        short_label: Annotated[str, Form()] = "",
        step: Annotated[str, Form()] = "",
        default_role: Annotated[str, Form()] = "",
        primary_function: Annotated[str, Form()] = "",
        step_reason: Annotated[str, Form()] = "",
        description: Annotated[str, Form()] = "",
        source_materials: Annotated[str, Form()] = "",
        allergens: Annotated[str, Form()] = "",
        allergens_possible: Annotated[str, Form()] = "",
        source_unclear: Annotated[str, Form()] = "",
        aliases: Annotated[str, Form()] = "",
        references: Annotated[str, Form()] = "",
        reviewed: Annotated[str, Form()] = "",
    ) -> Any:
        form = {
            "short_label": short_label,
            "step": step.strip(),
            "default_role": default_role,
            "primary_function": primary_function,
            "step_reason": step_reason,
            "description": description,
            "source_materials": source_materials,
            "allergens": allergens,
            "allergens_possible": allergens_possible,
            "source_unclear": bool(source_unclear),
            "aliases": aliases,
            "references": references,
            "reviewed": bool(reviewed),
        }
        with session_scope() as session:
            ing = session.get(Ingredient, ingredient_id)
            if ing is None:
                return page(request, "missing.html", status=404)
            if not _same(csrf, csrf_token):
                raise HTTPException(403, "Missing or invalid form token. Reload the page and retry.")

            def reject(message: str) -> HTMLResponse:
                session.rollback()
                return edit_page(request, ing, form, status=400, rescored=None, error=message)

            if form["step"] not in {"1", "2", "3", "4", "5"}:
                return reject("Step must be a whole number from 1 to 5.")
            if default_role not in ROLES:
                return reject("Role must be functional or cosmetic.")
            if primary_function and primary_function not in PRIMARY_FUNCTIONS:
                return reject("Function must be one of the listed functions, or empty.")
            for raw in (allergens, allergens_possible):
                if (bad := _unknown_allergen(raw)) is not None:
                    return reject(f'Unknown allergen "{bad}". Use: {", ".join(ALLERGEN_KEYS)}.')
            try:
                refs = _parse_references(references)
            except ValueError as exc:
                return reject(str(exc))

            kb = get_deps().kb_factory(session)
            wanted_aliases = list(
                dict.fromkeys(n for n in map(normalize_name, _lines(aliases)) if n)
            )
            taken = session.scalars(
                select(IngredientAlias.name).where(
                    IngredientAlias.name.in_(wanted_aliases),
                    IngredientAlias.ingredient_id != ing.id,
                )
            ).all()
            if taken:
                return reject(f'Alias "{taken[0]}" already belongs to another ingredient.')

            ing.short_label = " ".join(short_label.split()) or None
            ing.step = int(form["step"])
            ing.default_role = default_role
            ing.primary_function = primary_function or None
            ing.step_reason = step_reason.strip()
            ing.description = description.strip()
            ing.source_materials = _csv(source_materials)
            ing.allergens = _allergen_keys(allergens)
            ing.allergens_possible = _allergen_keys(allergens_possible)
            ing.source_unclear = form["source_unclear"]
            ing.references = refs
            if reviewed:
                ing.status = "reviewed"
                ing.reviewed_at = datetime.now(UTC)
                ing.needs_review = False  # the note stays, as a record of what the models disagreed on
            elif ing.status == "pending_research":
                ing.status = "ai"  # an owner edit must never be re-researched over
            session.flush()

            keep = {*wanted_aliases, normalize_name(ing.canonical_name)}
            session.execute(
                delete(IngredientAlias).where(
                    IngredientAlias.ingredient_id == ing.id, IngredientAlias.name.not_in(keep)
                )
            )
            for name in [ing.canonical_name, *wanted_aliases]:
                kb.add_alias(ing, name)
            session.commit()  # make the edit visible before rescoring reads it

            count = rescore_products_with(session, get_deps(), ing.id)
        return RedirectResponse(f"/admin/ingredients/{ingredient_id}?rescored={count}", 303)

    return router
