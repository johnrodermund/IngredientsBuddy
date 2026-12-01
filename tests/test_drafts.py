import pytest

from ingredientsbuddy.drafts import DRAFT_TTL_S, BadDraft, make_token, open_token

SECRET = b"s" * 32
READ = {"ingredients_text": "wheat flour, water", "is_food_label": True}


def token(now=1000.0, barcode="0099999999990"):
    return make_token(SECRET, barcode, READ, "claude-haiku-5-5", 0.0003, now)


def test_round_trip():
    d = open_token(SECRET, token(), "0099999999990", 1000.0 + DRAFT_TTL_S)
    assert d == {"read_json": READ, "model": "claude-haiku-5-5", "cost_usd": 0.0003}


def test_save_rejects_tampered_token():
    payload, sig = token().split(".")
    flipped = ("A" if payload[5] != "A" else "B").join([payload[:5], payload[6:]])
    with pytest.raises(BadDraft):
        open_token(SECRET, f"{flipped}.{sig}", "0099999999990", 1001.0)
    with pytest.raises(BadDraft):
        open_token(b"x" * 32, token(), "0099999999990", 1001.0)  # other secret


def test_save_rejects_expired_token():
    assert DRAFT_TTL_S == 1800
    with pytest.raises(BadDraft):
        open_token(SECRET, token(), "0099999999990", 1000.0 + 1801)


def test_save_rejects_token_for_other_barcode():
    with pytest.raises(BadDraft):
        open_token(SECRET, token(), "0012345678905", 1001.0)


@pytest.mark.parametrize("junk", ["", "nodot", "a.b.c", "!!!.???", "e30.e30"])
def test_malformed_tokens_rejected(junk):
    with pytest.raises(BadDraft):
        open_token(SECRET, junk, "0099999999990", 1001.0)
