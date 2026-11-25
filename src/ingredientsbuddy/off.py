import math
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from ingredientsbuddy.config import Settings

OFF_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
OFF_FIELDS = (
    "code,product_name,brands,categories_hierarchy,ingredients_text_en,ingredients_text,"
    "nutriments,serving_quantity,allergens_tags,traces_tags,nova_group,product_type"
)


class OffUnavailable(Exception):
    """Open Food Facts could not be reached or answered with a server error."""


def normalize_barcode(code: str) -> list[str]:
    """Digits only; returns lookup candidates (a 12-digit UPC-A may be stored as EAN-13)."""
    digits = re.sub(r"\D", "", code)
    if len(digits) not in (8, 12, 13, 14):
        raise ValueError(f"unsupported barcode length: {len(digits)}")
    candidates = [digits]
    if len(digits) == 12:
        candidates.append("0" + digits)
    return candidates


@dataclass
class OffProduct:
    barcode: str
    name: str | None
    brand: str | None
    categories: list[str] = field(default_factory=list)
    ingredients_text: str | None = None
    nutriments: dict[str, Any] = field(default_factory=dict)
    serving_quantity: float | None = None
    allergens: list[str] = field(default_factory=list)
    traces: list[str] = field(default_factory=list)
    nova_group: int | None = None
    product_type: str | None = None


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_str(value: Any) -> str | None:
    return value.strip().lower() or None if isinstance(value, str) else None


def _parse(barcode: str, p: dict[str, Any]) -> OffProduct:
    text = p.get("ingredients_text_en") or p.get("ingredients_text") or None
    return OffProduct(
        barcode=barcode,
        name=p.get("product_name") or None,
        brand=p.get("brands") or None,
        categories=list(p.get("categories_hierarchy") or []),
        ingredients_text=text.strip() if text and text.strip() else None,
        nutriments=dict(p.get("nutriments") or {}),
        serving_quantity=_to_float(p.get("serving_quantity")),
        allergens=list(p.get("allergens_tags") or []),
        traces=list(p.get("traces_tags") or []),
        nova_group=_to_int(p.get("nova_group")),
        product_type=_to_str(p.get("product_type")),
    )


class OffClient:
    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        self._ua = settings.off_user_agent
        self._http = http or httpx.Client(timeout=10.0)

    def fetch(self, barcode: str) -> OffProduct | None:
        """One product by exact barcode; None when OFF does not have it."""
        try:
            resp = self._http.get(
                OFF_URL.format(barcode=barcode),
                params={"fields": OFF_FIELDS},
                headers={"User-Agent": self._ua},
            )
        except httpx.HTTPError as exc:
            raise OffUnavailable(str(exc)) from exc
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise OffUnavailable(f"Open Food Facts returned {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise OffUnavailable("Open Food Facts returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise OffUnavailable("Open Food Facts returned an unexpected response")
        if data.get("status") != 1 or not isinstance(data.get("product"), dict):
            return None
        return _parse(barcode, data["product"])
