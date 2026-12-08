"""The places gazetteer and resolver: place text from labels and the web turned into map points."""

import pytest

from ingredientsbuddy import places
from ingredientsbuddy.places import Resolved


def keys(texts: list[str]) -> tuple[str, ...]:
    return tuple(p.key for p in places.resolve(texts).places)


@pytest.mark.parametrize(
    "texts",
    [["en:united-states"], ["USA"], ["etats-unis"], ["united-states"], ["U.S.A."], ["États-Unis"]],
)
def test_country_aliases(texts):
    assert keys(texts) == ("us",)


def test_country_aliases_all_in_one_call():
    assert keys(["en:united-states", "USA", "etats-unis", "united-states"]) == ("us",)


def test_state_beats_country():
    got = places.resolve(["Plano, Texas, USA"])
    assert tuple(p.key for p in got.places) == ("us-tx",)
    assert got.unmatched == ("plano",)


def test_state_code_needs_context():
    assert "us-fl" not in keys(["Zephyrhills FL"])
    assert keys(["Zephyrhills, FL"]) == ("us-fl",)


def test_state_code_with_us_name_in_entry():
    assert keys(["TX; USA"]) == ("us-tx",)


@pytest.mark.parametrize("text", ["made in the usa or canada", "in", "or", "me", "Product of Italy or Spain"])
def test_no_state_from_words(text):
    assert not any(p.key.startswith("us-") for p in places.resolve([text]).places)


def test_lists():
    assert keys(["Italy, Asia, India"]) == ("it", "region:asia", "in")


def test_and_splits_but_not_inside_a_name():
    assert keys(["Canada and Mexico"]) == ("ca", "mx")
    assert keys(["Bosnia and Herzegovina"]) == ("ba",)
    assert keys(["en:trinidad-and-tobago"]) == ("tt",)


def test_name_with_a_comma_kept_whole():
    assert keys(["Washington, D.C."]) == ("us-dc",)


def test_georgia_follows_context():
    assert keys(["Atlanta, Georgia, USA"]) == ("us-ga",)
    assert keys(["Tbilisi, Georgia"]) == ("ge",)


@pytest.mark.parametrize("text", ["Unknown", "Unspecified", "n/a", "", "various", "Other", "en:unknown"])
def test_junk(text):
    assert places.resolve([text]) == Resolved((), ())


def test_order_kept_and_duplicates_removed():
    got = places.resolve(["Spain, Italy", "italie; Spain", "Narnia", "narnia"])
    assert tuple(p.key for p in got.places) == ("es", "it")
    assert got.unmatched == ("narnia",)


def test_address_dropped():
    got = places.resolve(["General Mills Sales Inc. Minneapolis MN 55440 USA"])
    assert got.places == ()
    assert got.unmatched == ()


def test_long_text_dropped():
    assert places.resolve(["a" * 61]).unmatched == ()
    assert places.resolve(["a" * 60]).unmatched == ("a" * 60,)


def test_html_is_just_text():
    got = places.resolve(["<script>alert(1)</script>"])
    assert got.places == ()


def test_required_aliases():
    for alias, key in [
        ("usa", "us"),
        ("u.s.a.", "us"),
        ("u.s.", "us"),
        ("united states of america", "us"),
        ("etats-unis", "us"),
        ("états-unis", "us"),
        ("méxico", "mx"),
        ("italie", "it"),
        ("grèce", "gr"),
    ]:
        assert keys([alias]) == (key,), alias


def test_named_regions():
    for key in [
        "region:asia",
        "region:latin-america",
        "region:us-midwest",
        "region:west-africa",
        "region:southeast-asia",
    ]:
        place = places.get(key)
        assert place is not None and place.kind == "region", key
    assert places.get("region:us-midwest").country == "us"
    assert places.get("region:asia").country is None
    assert keys(["Southeast Asia"]) == ("region:southeast-asia",)


def test_get():
    us = places.get("us")
    assert us.name == "United States" and us.kind == "country" and us.country == "us"
    assert places.get("us-mn").kind == "state"
    assert places.get("nowhere") is None


def test_mentions():
    assert places.mentions("Our oats are grown in Canada.", places.get("ca")) is True
    assert places.mentions("Canadian-style bacon", places.get("ca")) is False
    assert places.mentions("Made in Georgia, USA", places.get("us-ga")) is True
    assert places.mentions("Grown in the U.S.A. by farmers", places.get("us")) is True
    assert places.mentions("Ships from Grèce", places.get("gr")) is True


def test_mentions_never_uses_state_codes():
    assert places.mentions("Plano, TX 75024", places.get("us-tx")) is False
    assert places.mentions("Come in and see", places.get("us-in")) is False


def test_every_key_unique_and_in_range():
    all_keys = [p.key for p in places.ALL_PLACES]
    assert len(all_keys) == len(set(all_keys))
    for p in places.ALL_PLACES:
        assert -90 <= p.lat <= 90, p.key
        assert -180 <= p.lon <= 180, p.key
        if p.kind == "state":
            assert p.country == "us", p.key
        if p.kind == "country":
            assert p.country == p.key, p.key


def test_coverage():
    kinds = [p.kind for p in places.ALL_PLACES]
    assert kinds.count("country") == 249  # every ISO 3166-1 alpha-2 code
    assert kinds.count("state") == 51  # 50 states plus DC
    assert places.get("us-dc") is not None
