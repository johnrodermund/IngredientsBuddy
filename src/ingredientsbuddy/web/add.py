"""Shopper flow: add a product we couldn't score from cropped label photos.

GET  /add/{code}       the page (static/add.js does cropping, consent and the check form)
POST /add/{code}/read  cropped photos -> the label reader -> a signed draft (photos dropped here)
POST /add/{code}/save  the checked fields + draft token -> a pending submission -> /p/{code}

The code `no-barcode` adds a product that has no barcode: nothing is looked up, the shopper must give
a name, and saved no-barcode products that look like the same one are offered first ("Is it one of
these?"); the form comes back with different=1 when the shopper says it is a new product.

Every step looks the barcode up again first: if Open Food Facts or USDA now have its ingredients,
the shopper is sent to the product and nothing is read or saved.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from ingredientsbuddy import tracing
from ingredientsbuddy.budget import Budget
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.db import session_scope
from ingredientsbuddy.drafts import BadDraft, make_token, open_token
from ingredientsbuddy.labels import (
    MAX_LEN,
    NUTRITION_FIELDS,
    LabelImage,
    allowed_categories,
    nutriments_from_label,
    read_label,
)
from ingredientsbuddy.llm import LLMUnavailable
from ingredientsbuddy.nobarcode import NO_BARCODE, find_matches, ingredient_names, save_no_barcode
from ingredientsbuddy.off import OffUnavailable, normalize_barcode, thread_key
from ingredientsbuddy.products import get_product
from ingredientsbuddy.scan import ScanDeps
from ingredientsbuddy.submissions import SavedFields, SubmissionRefused, is_unreviewed, save_submission
from ingredientsbuddy.web.forms import BadForm, BodyTooLarge, capped_form, capped_multipart
from ingredientsbuddy.web.ratelimit import RateLimiter

ROLES = ("ingredients", "nutrition", "front")
MAGIC = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}
NOT_A_LABEL = "This doesn't look like a food label"
UNREADABLE = "We couldn't read this label. Try a sharper, closer photo of just the ingredients."
PAUSED = "Adding products is paused for today."
REFUSED = {
    "has_ingredients": "This product already has an ingredient list.",
    "not_wanted": "We can only add products we couldn't find. Scan the barcode first.",
    "pending_exists": "Someone has already added this product; it is waiting for review.",
    "unreadable_words": "Replace each [?] with the word on the package, or delete it.",
}


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _media_type(data: bytes) -> str | None:
    return next((t for magic, t in MAGIC.items() if data.startswith(magic)), None)


def _status_and_error(response: Response) -> dict[str, Any]:
    """A label-read trace's output: the HTTP status, plus the message shown when it was refused."""
    out: dict[str, Any] = {"status": response.status_code}
    if response.status_code >= 400:
        try:
            out["error"] = json.loads(bytes(response.body))["error"]
        except (ValueError, KeyError, TypeError):
            pass
    return out


def _float(text: str | None) -> float | None:
    try:
        value = float(text) if text not in (None, "") else None
    except ValueError:
        return None
    return value if value is not None and value >= 0 else None


def build_add_router(
    get_deps: Callable[[], ScanDeps],
    page: Callable[..., HTMLResponse],
    client_key: Callable[[Request], str],
    label_client: Any = None,
    label_budget: Callable[[Session], Any] | None = None,
) -> APIRouter:
    router = APIRouter()
    # Built on the first request, not here: the image build imports the app with no settings.
    lazy: dict[str, Any] = {}
    lazy_lock = threading.Lock()

    def setup() -> dict[str, Any]:
        with lazy_lock:  # one secret per process, even when two first requests race
            if not lazy:
                settings = get_settings()
                lazy["secret"] = (settings.draft_secret or "").encode() or secrets.token_bytes(32)
                lazy["reads"] = RateLimiter(settings.label_reads_per_hour, window_s=3600)
                lazy["saves"] = RateLimiter(settings.label_saves_per_day, window_s=86400)
                lazy["matches"] = RateLimiter(settings.no_barcode_matches_per_hour, window_s=3600)
            return lazy

    def budget_for(session: Session) -> Any:
        if label_budget is not None:
            return label_budget(session)
        return Budget(session, get_settings(), own_session=False)

    def client_hash(request: Request) -> str:
        """Salted hash of the client key: limits and submissions never hold a raw IP."""
        return hashlib.sha256(setup()["secret"] + client_key(request).encode()).hexdigest()

    def still_missing(session: Session, code: str) -> bool:
        """Look the barcode up again; True when OFF/USDA still lack its ingredients (always for a
        product with no barcode: there is nothing to look up)."""
        if code == NO_BARCODE:
            return True
        deps = get_deps()
        lookup = get_product(session, deps.off, code, datetime.now(UTC), fdc=deps.fdc)
        return lookup.status in ("not_found", "no_ingredients")

    def to_product(code: str) -> RedirectResponse:
        return RedirectResponse(f"/p/{code}", status_code=303)

    @router.get("/add/{code}", response_class=HTMLResponse)
    def add_page(request: Request, code: str) -> Response:
        try:
            if code != NO_BARCODE:
                normalize_barcode(code)
        except ValueError:
            return to_product(code)
        with session_scope() as session:
            try:
                if not still_missing(session, code):
                    return to_product(code)
            except OffUnavailable:
                return page(request, "off_down.html", status=503)
            categories = allowed_categories(session, get_settings())
        return page(request, "add.html", code=code, categories=categories)

    @router.post("/add/{code}/read")
    async def read(request: Request, code: str) -> Response:
        settings = get_settings()
        try:
            if code != NO_BARCODE:
                normalize_barcode(code)
        except ValueError:
            return _error(400, "That doesn't look like a barcode.")
        try:
            form = await capped_multipart(
                request, settings.label_max_request_bytes, settings.label_max_files + 1, 10
            )
        except BodyTooLarge:
            return _error(413, "The photos are too large.")
        except BadForm:
            return _error(400, "A photo of the ingredient list is needed.")
        uploads = [(k, v) for k, v in form.multi_items() if isinstance(v, UploadFile)]
        if len(uploads) > settings.label_max_files:
            return _error(413, "Send at most three photos.")
        roles = [k for k, _ in uploads]
        if "ingredients" not in roles or len(set(roles)) != len(roles) or not set(roles) <= set(ROLES):
            return _error(400, "A photo of the ingredient list is needed.")
        images = []
        for role, upload in uploads:
            data = await upload.read(settings.label_max_file_bytes + 1)
            if len(data) > settings.label_max_file_bytes:
                return _error(413, "A photo is too large.")
            media_type = _media_type(data)
            if media_type is None:
                return _error(415, "Photos must be JPEG or PNG.")
            images.append(LabelImage(role, media_type, data))  # type: ignore[arg-type]
        await form.close()
        if not setup()["reads"].allow(client_hash(request)):
            return _error(429, "Too many photo readings from you this hour. Please try again later.")
        return await run_in_threadpool(_read_sync, code, images)

    # Traced with the code, the model, token counts, cost, what the reader read and the HTTP status.
    # Never the photos: `images` stays out of the inputs, and the label client is not wrapped by
    # LangSmith (its automatic tracing would upload the images with the call).
    @tracing.traced(
        "label read",
        inputs=lambda code, images: {"code": code, "photos": len(images)},
        thread=lambda code, images: None if code == NO_BARCODE else thread_key(code),
        outputs=_status_and_error,
    )
    def _read_sync(code: str, images: list[LabelImage]) -> Response:
        settings = get_settings()
        with session_scope() as session:
            try:
                if not still_missing(session, code):
                    return _error(409, "This product already has an ingredient list.")
            except OffUnavailable:
                return _error(503, "Open Food Facts isn't responding right now. Please try again.")
            budget = budget_for(session)
            if not budget.can_spend():
                return _error(503, PAUSED)
            categories = allowed_categories(session, settings)
            try:
                reading = read_label(images, categories, settings, client=label_client)
            except LLMUnavailable:
                return _error(503, "The label reader isn't responding right now. Please try again.")
            finally:
                images.clear()  # drop the photo bytes as soon as the model has seen them
            cost = budget.record(reading.usage)
            tracing.record(
                model=reading.usage.model_id,
                input_tokens=reading.usage.input_tokens,
                output_tokens=reading.usage.output_tokens,
                cost_usd=float(cost or 0),
                is_food_label=reading.is_food_label,
                ingredients_readable=reading.ingredients_readable,
                reading=reading.to_json(),
            )
            session.commit()
        if not reading.is_food_label:
            return _error(422, NOT_A_LABEL)
        if reading.ingredients_readable == "none" or not reading.ingredients_text:
            return _error(422, UNREADABLE)
        read_json = reading.to_json()
        token = make_token(setup()["secret"], code, read_json, settings.label_model, float(cost or 0), time.time())
        return JSONResponse(
            {
                "reading": read_json,
                "nutriments": nutriments_from_label(reading.nutrition, reading.serving_size_g),
                "token": token,
            }
        )

    @router.post("/add/{code}/save")
    async def save(request: Request, code: str) -> Response:
        try:
            form = await capped_form(request, get_settings().label_max_form_bytes)
        except BodyTooLarge:
            return page(request, "add_error.html", status=413, code=code,
                        message="That was too much text. Please shorten it.")
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        return await run_in_threadpool(_save_sync, request, code, fields)

    # Traced with the code, the fields the shopper confirmed, which of them differ from what the
    # label reader read (where the reader goes wrong), and the HTTP status.
    @tracing.traced(
        "label saved",
        inputs=lambda request, code, form: {"code": code},
        thread=lambda request, code, form: None if code == NO_BARCODE else thread_key(code),
        outputs=lambda response: {"status": response.status_code},
    )
    def _save_sync(request: Request, code: str, form: dict[str, str]) -> Response:
        settings = get_settings()

        def refuse(status: int, message: str) -> HTMLResponse:
            tracing.record(error=message)
            return page(request, "add_error.html", status=status, code=code, message=message)

        no_barcode = code == NO_BARCODE
        try:
            candidates = [] if no_barcode else normalize_barcode(code)
        except ValueError:
            return refuse(400, "That doesn't look like a barcode.")
        try:
            draft = open_token(setup()["secret"], form.get("token", ""), code, time.time())
        except BadDraft:
            return refuse(400, "This page has expired. Please read the label again.")
        values = {k: (form.get(k) or "").strip() for k in ("name", "brand", "size_text", "ingredients_text")}
        limits = {"name": "product_name", "brand": "brand", "size_text": "size_text",
                  "ingredients_text": "ingredients_text"}
        for key, limit_key in limits.items():
            if len(values[key]) > MAX_LEN[limit_key]:
                return refuse(400, "One of the fields is too long.")
        if no_barcode and not values["name"]:
            return refuse(400, "Please give the product a name.")
        with session_scope() as session:
            try:
                if not still_missing(session, code):
                    return to_product(code)
            except OffUnavailable:
                return page(request, "off_down.html", status=503)
            tag = (form.get("category_tag") or "").strip() or None
            if tag is not None and tag not in {t for t, _ in allowed_categories(session, settings)}:
                return refuse(400, "Please choose a category from the list.")
            if no_barcode and form.get("different") != "1":
                matches = find_matches(session, ingredient_names(values["ingredients_text"]), values["name"])
                if matches:  # the shopper decides; nothing is saved and no save slot is used
                    if not setup()["matches"].allow(client_hash(request)):
                        return refuse(429, "Too many tries from your connection this hour. Please try again later.")
                    tracing.record(matches=[p.barcode for p in matches])
                    return page(
                        request, "add_match.html", matches=matches,
                        unreviewed={p.barcode for p in matches if is_unreviewed(session, p)},
                        fields={k: v for k, v in form.items() if k != "different"},
                    )
            if not setup()["saves"].allow(client_hash(request)):
                return refuse(429, "Too many products added from your connection today.")
            serving = _float(form.get("serving_size_g"))
            nutrition = {k: _float(form.get(k)) for k in NUTRITION_FIELDS}
            saved = SavedFields(
                name=values["name"] or None,
                brand=values["brand"] or None,
                size_text=values["size_text"] or None,
                ingredients_text=values["ingredients_text"],
                serving_size_g=serving,
                nutriments=nutriments_from_label(nutrition, serving),
                category_tag=tag,
            )
            _record_saved(saved, nutrition, draft["read_json"])
            try:
                if no_barcode:
                    code = save_no_barcode(
                        session, saved, draft["read_json"], draft["model"], draft["cost_usd"],
                        client_hash(request), datetime.now(UTC),
                    ).barcode
                    tracing.note(thread_id=thread_key(code))  # the new product's own thread from here on
                else:
                    save_submission(
                        session, candidates, saved, draft["read_json"], draft["model"],
                        draft["cost_usd"], client_hash(request), datetime.now(UTC),
                    )
            except SubmissionRefused as exc:
                return refuse(409, REFUSED[exc.reason])
        return to_product(code)

    return router


def _record_saved(saved: SavedFields, nutrition: dict[str, float | None], read: dict[str, Any]) -> None:
    """Trace what the shopper confirmed and which fields they changed from the reader's draft."""
    confirmed = {
        "name": saved.name, "brand": saved.brand, "size_text": saved.size_text,
        "ingredients_text": saved.ingredients_text, "serving_size_g": saved.serving_size_g,
        "category_tag": saved.category_tag, "nutrition": nutrition,
    }
    as_read = {
        "name": read.get("product_name"), "brand": read.get("brand"), "size_text": read.get("size_text"),
        "ingredients_text": read.get("ingredients_text"), "serving_size_g": read.get("serving_size_g"),
        "category_tag": read.get("category_tag"),
        "nutrition": {k: read.get("nutrition", {}).get(k) for k in NUTRITION_FIELDS},
    }

    def same(a: Any, b: Any) -> bool:
        if isinstance(a, dict):
            return all(same(a.get(k), b.get(k)) for k in a)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) < 1e-9
        return (a or None) == (b or None)

    changed = [k for k in confirmed if not same(confirmed[k], as_read[k])]
    tracing.record(
        saved=confirmed,
        fields_changed=changed,
        ingredients_changed="ingredients_text" in changed,
        read_ingredients_text=as_read["ingredients_text"],
    )
