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
