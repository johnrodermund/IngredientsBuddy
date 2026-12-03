"""Products with no barcode (sauces, deli and market food).

Such a product is an ordinary `product` row keyed by an `nb-` id made from its cleaned ingredient
names, so scanning the same label again gives the same id. The `nb-` prefix can never be a barcode
(barcodes are digits only). A shopper always confirms a match: two brands can share an ingredient list.
"""

from __future__ import annotations

import hashlib
import re

from ingredientsbuddy.parsing import is_plausible_name, normalize_name, parse_ingredients

NO_BARCODE = "no-barcode"  # the add-flow code for "this product has no barcode"
NB_RE = re.compile(r"^nb-[0-9a-f]{12}(-[0-9]+)?$")


def is_nb_id(code: str) -> bool:
    return bool(NB_RE.match(code or ""))


def ingredient_names(ingredients_text: str) -> list[str]:
    """Sorted, unique, normalized top-level ingredient names ([] when none could be read)."""
    items, _ = parse_ingredients(ingredients_text or "")
    names = {normalize_name(item.name) for item in items}
    return sorted(n for n in names if n and is_plausible_name(n))


def base_id(names: list[str]) -> str:
    return "nb-" + hashlib.sha256("|".join(names).encode()).hexdigest()[:12]


MAX_SUFFIX = 50
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")


def _plain_name(name: str | None) -> str:
    return _NOT_ALNUM.sub("", (name or "").lower())


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def find_matches(session, names: list[str], product_name: str | None, limit: int = 3) -> list:
    """Saved no-barcode products that may be this one: the same id, ingredient names alike enough, or
    the same product name. Exact id first, then most alike. Never decides: the shopper confirms."""
    from sqlalchemy import select

    from ingredientsbuddy.config import get_settings
    from ingredientsbuddy.models import Product

    threshold = get_settings().no_barcode_match_threshold
    exact, wanted, plain = base_id(names), set(names), _plain_name(product_name)
    scored = []
    from sqlalchemy.orm import load_only

    columns = load_only(Product.barcode, Product.name, Product.brand, Product.ingredient_names,
                        Product.ingredients_text, Product.source)
    for product in session.scalars(select(Product).options(columns).where(Product.barcode.like("nb-%"))):
        alike = _jaccard(wanted, set(product.ingredient_names or []))
        same_id = product.barcode == exact
        same_name = bool(plain) and _plain_name(product.name) == plain
        if same_id or alike >= threshold or same_name:
            scored.append((not same_id, -alike, product.barcode, product))
    return [p for *_, p in sorted(scored, key=lambda t: t[:3])][:limit]


def save_no_barcode(session, fields, read_json: dict, model: str, cost_usd: float, client_hash: str, now):
    """Store a new no-barcode product and its pending submission. Commits.

    The id is the first free one of base, base-2, base-3, ...: a row someone else just created is never
    filled (two different products can share an ingredient list), and an id used before (a rejected
    product leaves its submission behind) is never handed out again, so old links, allergen checks and
    traces never land on a different product."""
    from sqlalchemy.dialects.postgresql import insert

    from sqlalchemy import select

    from ingredientsbuddy.models import LabelSubmission, Product
    from ingredientsbuddy.submissions import (
        UNREAD,
        SubmissionRefused,
        _add_submission,
        _apply_fields,
    )

    names = ingredient_names(fields.ingredients_text)
    if UNREAD in fields.ingredients_text or not names:
        raise SubmissionRefused("unreadable_words")
    base = base_id(names)
    used = set(session.scalars(select(LabelSubmission.barcode).where(LabelSubmission.barcode.like(f"{base}%"))))
    code = None
    for n in range(1, MAX_SUFFIX + 1):
        candidate = base if n == 1 else f"{base}-{n}"
        if candidate in used:
            continue
        code = session.execute(
            insert(Product)
            .values(barcode=candidate, fetched_at=now, source="user", product_type="food")
            .on_conflict_do_nothing()
            .returning(Product.barcode)
        ).scalar()
        if code:
            break
    if not code:
        raise SubmissionRefused("pending_exists")
    product = session.get(Product, code, populate_existing=True)
    filled = _apply_fields(product, fields, only_empty=False)
    product.ingredient_names = names
    product.last_scanned_at = now
    _add_submission(session, code, fields, read_json, model, cost_usd, client_hash, now, filled)
    session.commit()
    return product
