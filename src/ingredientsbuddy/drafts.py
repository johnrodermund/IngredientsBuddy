"""Signed label drafts: carry the model's reading from "read" to "save" without server storage.

Token = urlsafe-base64(JSON payload) "." urlsafe-base64(HMAC-SHA256(secret, payload)). The payload
holds the barcode, issue time, the model's reading, model id and cost, so a save needs a paid read
first and the stored reading can't be forged by the client.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from typing import Any

DRAFT_TTL_S = 1800  # 30 minutes


class BadDraft(Exception):
    """The token is malformed, forged, expired or for another barcode."""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def make_token(
    secret: bytes, barcode: str, read_json: dict, model: str, cost_usd: float, now: float
) -> str:
    payload = json.dumps(
        {"b": barcode, "t": now, "r": read_json, "m": model, "c": cost_usd},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    sig = hmac.new(secret, payload, hashlib.sha256).digest()
    return f"{_b64(payload)}.{_b64(sig)}"


def open_token(secret: bytes, token: str, barcode: str, now: float) -> dict[str, Any]:
    """{"read_json", "model", "cost_usd"} from a valid token; BadDraft otherwise."""
    try:
        payload_b64, sig_b64 = token.split(".")
        payload, sig = _unb64(payload_b64), _unb64(sig_b64)
    except (ValueError, TypeError) as exc:
        raise BadDraft("malformed") from exc
    if not hmac.compare_digest(sig, hmac.new(secret, payload, hashlib.sha256).digest()):
        raise BadDraft("bad signature")
    try:
        data = json.loads(payload)
        issued = float(data["t"])
        draft = {"read_json": dict(data["r"]), "model": str(data["m"]), "cost_usd": float(data["c"])}
        token_barcode = data["b"]
    except (ValueError, KeyError, TypeError) as exc:
        raise BadDraft("malformed payload") from exc
    if token_barcode != barcode:
        raise BadDraft("other barcode")
    if not 0 <= now - issued <= DRAFT_TTL_S:
        raise BadDraft("expired")
    return draft
