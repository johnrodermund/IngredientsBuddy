"""The places gazetteer and resolver: place text from labels and the web turned into map points."""

import unicodedata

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


def test_and_sub_parts_normalized_again():
    assert keys(["en:france and en:spain"]) == ("fr", "es")


def test_name_with_a_comma_kept_whole():
    assert keys(["Washington, D.C."]) == ("us-dc",)
    assert keys(["Washington, D.C., USA"]) == ("us-dc",)
    assert keys(["Rockville; Washington, D.C."]) == ("us-dc",)


def test_georgia_follows_context():
    assert keys(["Atlanta, Georgia, USA"]) == ("us-ga",)
    assert keys(["Tbilisi, Georgia"]) == ("ge",)
    assert keys(["Atlanta, Georgia"]) == ("ge",)
    assert keys(["Florida, Georgia"]) == ("us-fl", "us-ga")


def test_us_context_spans_all_entries_of_a_call():
    # Open Food Facts splits free text on commas and gives tags one per entry: the US context is
    # read over the whole list, as it is within one entry.
    assert keys(["Georgia", "USA"]) == ("us-ga",)
    assert keys(["Georgia, USA"]) == ("us-ga",)
    assert keys(["en:georgia", "en:united-states"]) == ("us-ga",)
    assert keys(["Texas", "USA"]) == ("us-tx",)
    assert keys(["Georgia"]) == ("ge",)
    assert keys(["Florida", "Georgia"]) == ("us-fl", "us-ga")
    assert keys(["Dover", "DE", "USA"]) == ("us-de",)


def test_bare_us_resolves_to_the_country():
    assert keys(["US"]) == ("us",)
    assert keys(["Made in Canada; US"]) == ("us",)
    assert places.mentions("Contact us for details", places.get("us")) is False


@pytest.mark.parametrize("text", ["Munich, DE", "Toronto, CA", "Mumbai, IN", "Paris, FR, Germany"])
def test_country_code_after_comma_is_not_a_state(text):
    assert not any(p.key.startswith("us-") for p in places.resolve([text]).places)


def test_country_code_state_with_us_name():
    assert keys(["Dover, DE, USA"]) == ("us-de",)
    assert keys(["Sacramento, CA; United States"]) == ("us-ca",)
    assert keys(["Plano, TX"]) == ("us-tx",)  # TX is no country code: a comma is enough


def test_decomposed_unicode_resolves():
    decomposed = unicodedata.normalize("NFD", "États-Unis")
    assert decomposed != "États-Unis"
    assert keys([decomposed]) == ("us",)
    assert places.mentions(unicodedata.normalize("NFD", "Produit de Grèce"), places.get("gr")) is True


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


def test_new_england_is_a_us_region_not_england():
    region = places.get("region:us-new-england")
    assert region is not None and region.kind == "region" and region.country == "us"
    assert keys(["New England"]) == ("region:us-new-england",)
    assert places.mentions("Made in New England", places.get("gb")) is False
    assert places.mentions("Made in New England", region) is True
    assert places.mentions("Made in England", places.get("gb")) is True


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


@pytest.mark.parametrize(
    "text, shorter, longer",
    [
        ("Our chiles are grown in New Mexico.", "mx", "us-nm"),
        ("Packed in New Jersey", "je", "us-nj"),
        ("Imported from North Korea", "kr", "kp"),
        ("Vanilla from Papua New Guinea", "gn", "pg"),
        ("Cashews from Guinea-Bissau", "gn", "gw"),
        ("Mined in West Virginia", "us-va", "us-wv"),
        ("Cocoa from the Democratic Republic of the Congo", "cg", "cd"),
    ],
)
def test_mentions_not_inside_a_longer_name(text, shorter, longer):
    assert places.mentions(text, places.get(shorter)) is False
    assert places.mentions(text, places.get(longer)) is True


def test_mentions_shorter_name_still_found_on_its_own():
    assert places.mentions("Grown in New Mexico and in Mexico", places.get("mx")) is True
    assert places.mentions("Grown in Virginia", places.get("us-va")) is True


def test_mentions_not_after_non():
    eu = places.get("region:european-union")
    assert places.mentions("Blend of non-EU honeys", eu) is False
    assert places.mentions("Blend of non EU honeys", eu) is False
    assert places.mentions("Blend of EU and non-EU honeys", eu) is True
    assert places.mentions("Grown in the EU", eu) is True
    assert places.mentions("Canon EU edition", eu) is True  # "non" only as its own word
    assert places.mentions("Blend of non\u2011EU honeys", eu) is False  # non-breaking hyphen
    assert places.mentions("Blend of non\u2013EU honeys", eu) is False  # en dash
    assert places.mentions("Blend of non\u00a0EU honeys", eu) is False  # no-break space


def test_mentions_non_longer_name_does_not_fall_through():
    assert places.mentions("Made in non-West Virginia plants", places.get("us-va")) is False
    assert places.mentions("Made in non-West Virginia plants", places.get("us-wv")) is False


def test_mentions_shared_name_names_both_namesakes():
    # Which Georgia a quote means is origin_check's call (fix round 3 ruling), not mentions'.
    for text in ("Peaches grown in Georgia, USA", "Wine from Tbilisi, Georgia"):
        assert places.mentions(text, places.get("us-ga")) is True
        assert places.mentions(text, places.get("ge")) is True


def test_mentions_non_with_spacing_and_invisible_characters():
    eu = places.get("region:european-union")
    for text in ("non - EU honeys", "non -\nEU honeys", "non-\u200bEU honeys", "non-\u2060EU honeys",
                 "non\u2043EU honeys", "non\u00adEU honeys",
                 # fix round 4: any run of non-word characters after "non"
                 "non\u00b7EU honeys", "non/EU honeys", "non-(EU) honeys", 'non-"EU" honeys',
                 "non-\u034fEU honeys", "non-\ufe0fEU honeys"):
        assert places.mentions(text, eu) is False, text


def test_name_spans_include_negated_and_longest_names():
    text = places.clean("Made in non-West Virginia and Canada")
    spans = [(text[a:b], keys) for a, b, keys in places.name_spans(text)]
    assert spans == [("west virginia", frozenset({"us-wv"})), ("canada", frozenset({"ca"}))]


def test_namesakes():
    assert places.namesakes(places.get("us-ga")) == (places.get("ge"),)
    assert places.namesakes(places.get("ge")) == (places.get("us-ga"),)
    assert places.namesakes(places.get("ca")) == ()


def test_normalize_text():
    assert places.normalize_text("  Non\u2011EU\u00a0\n Honeys\u00ad ") == "non-eu honeys"
    assert places.normalize_text("A\u2212B \u2014 C") == "a-b - c"
    assert places.normalize_text("Non\u2043E\u200bU\u2060 x\u2e3ay") == "non-eu x-y"  # Cf removed, Pd and U+2043 to "-"
    assert places.normalize_text("Geor\u00adGIA", fold=False) == "GeorGIA"
    # fix round 4: U+034F and variation selectors removed (accents kept); apostrophe variants as "'"
    assert places.normalize_text("E\u034fU\ufe0f C\u00f4te") == "eu c\u00f4te"
    assert places.normalize_text("isn`t isn\u00b4t isn\u02bct isn\u2018t isn\u2019t") == "isn't isn't isn't isn't isn't"


def write_gazetteer(tmp_path, countries, states=(), regions=()):
    path = tmp_path / "places.yaml"
    lists = {"countries": countries, "states": states, "regions": regions}
    path.write_text("".join(f"{name}: [{', '.join(items)}]\n" for name, items in lists.items()), "utf-8")
    return path


def test_load_rejects_name_collisions(tmp_path):
    clash = write_gazetteer(
        tmp_path,
        ['{key: "aa", name: Alpha, lat: 0, lon: 0}', '{key: "bb", name: Beta, lat: 0, lon: 0, aliases: [alpha]}'],
    )
    with pytest.raises(ValueError, match="alpha"):
        places._load(clash)


def test_load_allows_one_state_and_one_non_state(tmp_path):
    ok = write_gazetteer(
        tmp_path,
        ['{key: "ge", name: Georgia, lat: 0, lon: 0}'],
        ['{key: "us-ga", code: "GA", name: Georgia, lat: 0, lon: 0}'],
    )
    places._load(ok)
    two_states = write_gazetteer(
        tmp_path,
        [],
        [
            '{key: "us-aa", code: "AA", name: Same, lat: 0, lon: 0}',
            '{key: "us-bb", code: "BB", name: Same, lat: 0, lon: 0}',
        ],
    )
    with pytest.raises(ValueError, match="same"):
        places._load(two_states)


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
