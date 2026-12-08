import math
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from ingredientsbuddy.config import Settings
from ingredientsbuddy.nobarcode import is_nb_id

OFF_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
OFF_FIELDS = (
    "code,product_name,brands,categories_hierarchy,ingredients_text_en,ingredients_text,"
    "nutriments,serving_quantity,allergens_tags,traces_tags,nova_group,product_type,"
    "image_front_small_url,image_front_url,"
    "origins,origins_tags,manufacturing_places,manufacturing_places_tags"
)
# Place lists from Open Food Facts are volunteer text: at most this many entries, each this long.
PLACES_MAX = 10
PLACE_MAX_CHARS = 120
# Open Food Facts serves product photos from these hosts; any other image URL is never shown.
OFF_IMAGE_HOSTS = frozenset({"images.openfoodfacts.org", "static.openfoodfacts.org"})


class OffUnavailable(Exception):
    """Open Food Facts could not be reached or answered with a server error."""


def normalize_barcode(code: str) -> list[str]:
    """Digits only; returns lookup candidates (a 12-digit UPC-A may be stored as EAN-13). A no-barcode
    product's nb- id is its own only candidate."""
    if is_nb_id(code):
        return [code]
    digits = re.sub(r"\D", "", code)
    if len(digits) not in (8, 12, 13, 14):
        raise ValueError(f"unsupported barcode length: {len(digits)}")
    candidates = [digits]
    if len(digits) == 12:
        candidates.append("0" + digits)
    return candidates


def thread_key(code: str) -> str:
    """One name per product for LangSmith threads: digits, zero-padded to 13 (a UPC-A scan and its
    stored EAN-13 form match). Never raises; an odd code is used as its digits. An nb- id is kept whole
    (its hex digits alone could match a real barcode's thread)."""
    if is_nb_id(code):
        return code
    digits = re.sub(r"\D", "", code)
    return digits.lstrip("0").zfill(13) if 0 < len(digits) <= 14 else (digits or code)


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
    image_url: str | None = None
    origins: list[str] = field(default_factory=list)  # where the ingredients come from
    manufacturing_places: list[str] = field(default_factory=list)  # where it was made
    source: str = "off"  # where the record came from: off, usda or off+usda


def safe_image_url(url: Any) -> str | None:
    """The URL when it is https on an Open Food Facts image host (no credentials, default port)."""
    if not isinstance(url, str) or not url.strip():
        return None
    url = url.strip()
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or parts.hostname not in OFF_IMAGE_HOSTS:
        return None
    if parts.username is not None or parts.password is not None or port not in (None, 443):
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in "\"'<>\\" for ch in url):
        return None
    return url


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
        image_url=_image(p),
        origins=_places(p, "origins"),
        manufacturing_places=_places(p, "manufacturing_places"),
    )


def _places(p: dict[str, Any], key: str) -> list[str]:
    """OFF's `<key>_tags` when it is a non-empty list of strings, else the `<key>` text split on
    commas; trimmed, empties dropped, each entry capped, the first few kept."""
    tags = p.get(f"{key}_tags")
    if isinstance(tags, list) and tags and all(isinstance(t, str) for t in tags):
        raw = tags
    elif isinstance(p.get(key), str):
        raw = p[key].split(",")
    else:
        return []
    places = [entry.strip()[:PLACE_MAX_CHARS] for entry in raw]
    return [entry for entry in places if entry][:PLACES_MAX]


def _image(p: dict[str, Any]) -> str | None:
    """The small front photo, else the full one; the copied OFF value (shown only when safe)."""
    for key in ("image_front_small_url", "image_front_url"):
        value = p.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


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
