"""USDA FoodData Central (FDC) Branded Foods: the second product source, after Open Food Facts.

Records come back as `OffProduct` with source "usda", so products.py treats both sources alike.
FDC is optional and never blocks a scan: any failure is logged and reads as "not found".
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx
import yaml

from ingredientsbuddy.config import Settings
from ingredientsbuddy.off import OffProduct

FDC_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
CATEGORY_MAP_PATH = Path(__file__).with_name("fdc_categories.yaml")
log = logging.getLogger(__name__)

# FDC nutrientNumber -> Open Food Facts nutriment key (Branded values are per 100 g/ml).
NUTRIENT_KEYS = {
    "208": "energy-kcal_100g",
    "204": "fat_100g",
    "606": "saturated-fat_100g",
    "605": "trans-fat_100g",
    "205": "carbohydrates_100g",
    "269": "sugars_100g",
    "539": "added-sugars_100g",
    "291": "fiber_100g",
    "203": "proteins_100g",
    "307": "sodium_100g",
}
# unitName (upper case) -> factor to the OFF unit (grams; kcal for energy).
MASS_UNITS = {"G": 1.0, "MG": 1e-3, "UG": 1e-6}
ENERGY_UNITS = {"KCAL": 1.0, "KJ": 1 / 4.184}
SERVING_UNITS = frozenset({"G", "GRM", "ML", "MLT"})


class _FdcError(Exception):
    pass


def _load_category_map(path: Path = CATEGORY_MAP_PATH) -> dict[str, list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k): [str(t) for t in v] for k, v in data.items()}


CATEGORY_MAP = _load_category_map()


def _digits(value: Any) -> str:
    return re.sub(r"\D", "", value) if isinstance(value, str) else ""


def _gtin_key(value: Any) -> str:
    """A GTIN compared without leading zeros (FDC pads some to 14 digits)."""
    return _digits(value).lstrip("0")


def _nutriments(food: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for n in food.get("foodNutrients") or []:
        if not isinstance(n, dict):
            continue
        key = NUTRIENT_KEYS.get(str(n.get("nutrientNumber") or ""))
        unit = str(n.get("unitName") or "").upper()
        value = n.get("value")
        if key is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        units = ENERGY_UNITS if key.startswith("energy") else MASS_UNITS
        if unit not in units:
            continue
        out[key] = float(value) * units[unit]
    return out


def _name(description: Any) -> str | None:
    if not isinstance(description, str) or not description.strip():
        return None
    text = description.strip()
    return text.title() if text.isupper() else text


def _serving(food: dict[str, Any]) -> float | None:
    size = food.get("servingSize")
    unit = str(food.get("servingSizeUnit") or "").upper()
    if unit not in SERVING_UNITS or not isinstance(size, (int, float)) or isinstance(size, bool):
        return None
    return float(size)


def _to_product(barcode: str, food: dict[str, Any]) -> OffProduct:
    text = food.get("ingredients")
    text = text.strip() if isinstance(text, str) else ""
    brand = food.get("brandName") or food.get("brandOwner") or None
    return OffProduct(
        barcode=barcode,
        name=_name(food.get("description")),
        brand=brand.strip() if isinstance(brand, str) and brand.strip() else None,
        # The search endpoint names it foodCategory; the food-details endpoint brandedFoodCategory.
        categories=list(
            CATEGORY_MAP.get(
                str(food.get("foodCategory") or food.get("brandedFoodCategory") or ""), []
            )
        ),
        ingredients_text=text or None,
        nutriments=_nutriments(food),
        serving_quantity=_serving(food),
        nova_group=None,
        product_type="food",
        image_url=None,
        source="usda",
    )


class FdcClient:
    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        if not settings.fdc_api_key:
            raise ValueError("FdcClient needs settings.fdc_api_key")
        self._key = settings.fdc_api_key
        self._timeout = settings.fdc_timeout_s
        self._http = http or httpx.Client(timeout=settings.fdc_timeout_s)

    def _search(self, query: str, page_size: int) -> list[dict[str, Any]]:
        try:
            resp = self._http.get(
                FDC_SEARCH_URL,
                params={
                    "api_key": self._key,
                    "query": query,
                    "dataType": "Branded",
                    "pageSize": page_size,
                },
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            # The exception text can include the request URL, which carries the key.
            raise _FdcError(type(exc).__name__) from exc
        if resp.status_code >= 400:
            raise _FdcError(f"HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise _FdcError("invalid JSON") from exc
        if not isinstance(data, dict) or not isinstance(data.get("foods", []), list):
            raise _FdcError("unexpected response")
        return [f for f in data.get("foods") or [] if isinstance(f, dict)]

    def fetch(self, barcode: str) -> OffProduct | None:
        """The product whose GTIN equals `barcode` (leading zeros ignored); None if none or on failure."""
        wanted = _gtin_key(barcode)
        if not wanted:
            return None
        # FDC's search only finds a GTIN in the exact form it stored, so try each padding.
        forms = list(dict.fromkeys([_digits(barcode), *(wanted.zfill(n) for n in (12, 13, 14))]))
        for form in forms:
            try:
                foods = self._search(form, 25)
            except _FdcError as exc:
                log.warning("USDA FoodData Central unavailable: %s", exc)
                return None
            matches = [f for f in foods if _gtin_key(f.get("gtinUpc")) == wanted]
            if matches:
                latest = max(matches, key=lambda f: str(f.get("publishedDate") or ""))
                return _to_product(barcode, latest)
        return None

    def search(self, query: str, limit: int = 5) -> list[OffProduct]:
        """Branded foods matching a name/brand query; [] on failure."""
        try:
            foods = self._search(query, limit)
        except _FdcError as exc:
            log.warning("USDA FoodData Central unavailable: %s", exc)
            return []
        return [_to_product(_digits(f.get("gtinUpc")), f) for f in foods[:limit]]


def make_fdc_client(settings: Settings, http: httpx.Client | None = None) -> FdcClient | None:
    """The FDC client, or None when no API key is configured."""
    return FdcClient(settings, http) if settings.fdc_api_key else None
