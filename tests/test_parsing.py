import json

import pytest

from ingredientsbuddy.parsing import (
    MAX_INGREDIENT_NAME,
    is_plausible_name,
    normalize_name,
    split_ingredients,
)
from ingredientsbuddy.scoring.engine import leaf_weights, load_rules

RULES = load_rules()


def test_us_style_list():
    items = split_ingredients("INGREDIENTS: Enriched Flour (Wheat Flour, Niacin, Reduced Iron), Sugar, Contains 2% or less of: Salt, Soybean Oil.")
    assert [i.name for i in items] == ["enriched flour", "sugar", "salt", "soybean oil"]
    assert [s.name for s in items[0].sub] == ["wheat flour", "niacin", "reduced iron"]
    assert [i.minor for i in items] == [False, False, True, True]


def test_and_or_marked_unclear():
    (item,) = split_ingredients("soybean and/or canola oil")
    assert item.unclear


def test_brackets_nested_and_unbalanced_do_not_crash():
    items = split_ingredients("chocolate [sugar, cocoa butter (emulsifier: soy lecithin)], milk (")
    assert items[0].sub[1].sub[0].name == "soy lecithin" and items[0].sub[1].sub[0].note == "emulsifier"
    assert items[-1].name == "milk"


def test_normalize():
    assert normalize_name(" Organic Cane Sugar* 12% ") == "cane sugar"


def test_leaf_weights_split_subs_and_minor():
    w = dict((p.name, round(x, 3)) for p, x in leaf_weights(split_ingredients("a (b, c), d, contains 2% or less of: e"), RULES))
    assert w == {"b": 0.5, "c": 0.5, "d": 0.5, "e": round(0.25 / 3, 3)}


def test_all_caps_and_trailing_period():
    items = split_ingredients("INGREDIENTS: WHOLE GRAIN OATS, CANE SUGAR, SALT.")
    assert [i.name for i in items] == ["whole grain oats", "cane sugar", "salt"]


def test_empty_whitespace_and_empty_segments():
    assert split_ingredients("") == []
    assert split_ingredients("  \n ") == []
    assert [i.name for i in split_ingredients("a,, b,")] == ["a", "b"]


def test_minor_marker_variants():
    for marker in ("Contains less than 2% of", "less than 2% of:", "2% or less of", "CONTAINS 2% OR LESS OF:"):
        items = split_ingredients(f"a, {marker} b, c")
        assert [(i.name, i.minor) for i in items] == [("a", False), ("b", True), ("c", True)]


def test_marker_after_period():
    items = split_ingredients("sugar. Contains 2% or less of salt, yeast")
    assert [(i.name, i.minor) for i in items] == [("sugar", False), ("salt", True), ("yeast", True)]


def test_non_list_parenthetical_dropped():
    (item,) = split_ingredients("salt (for flavor)")
    assert item.name == "salt" and item.sub == () and item.note == "for flavor"


def test_unbalanced_and_stray_brackets():
    assert [i.name for i in split_ingredients("a (b, c, d")] == ["a"]
    assert [s.name for s in split_ingredients("a (b, c, d")[0].sub] == ["b", "c", "d"]
    assert [i.name for i in split_ingredients("a), b]")] == ["a", "b"]
    assert [s.name for s in split_ingredients("a [b; c")[0].sub] == ["b", "c"]


def test_normalize_symbols():
    assert normalize_name("Salt & Pepper†.") == "salt and pepper"


def test_and_or_inside_parenthetical_is_unclear():
    (item,) = split_ingredients("vegetable oil (soybean and/or canola oil)")
    assert (item.name, item.note, item.unclear) == ("vegetable oil", "soybean and/or canola oil", True)


def test_uppercase_and_or():
    (item,) = split_ingredients("SOYBEAN AND/OR CANOLA OIL")
    assert item.unclear


def test_notes():
    a, b = split_ingredients("enriched flour (wheat flour), natural flavor (contains milk)")
    assert (a.name, a.note, a.sub) == ("enriched flour", "wheat flour", ())
    assert (b.name, b.note) == ("natural flavor", "contains milk")


def test_colon_header_becomes_sub_note():
    (item,) = split_ingredients("chocolate (emulsifier: soy lecithin, x)")
    assert [(s.name, s.note) for s in item.sub] == [("soy lecithin", "emulsifier"), ("x", "emulsifier")]


def test_unclear_sub_propagates():
    (item,) = split_ingredients("a (b and/or c, d)")
    assert item.unclear


def test_marker_needs_left_boundary():
    items = split_ingredients("a, 12% or less of b")
    assert not any(i.minor for i in items)


def test_minor_parent_with_subs_applies_factor_once():
    w = dict((p.name, round(x, 4)) for p, x in leaf_weights(split_ingredients("a, contains 2% or less of: b (c, d)"), RULES))
    assert w == {"a": 1.0, "c": round(0.25 / 2 / 2, 4), "d": round(0.25 / 2 / 2, 4)}


def test_nested_subs_weights():
    w = dict((p.name, x) for p, x in leaf_weights(split_ingredients("a (b (c, d), e)"), RULES))
    assert w == {"c": 0.25, "d": 0.25, "e": 0.5}


def test_list_over_cap_keeps_first_150():
    from ingredientsbuddy.parsing import MAX_INGREDIENTS, parse_ingredients

    assert (MAX_INGREDIENTS, MAX_INGREDIENT_NAME) == (150, 80)
    text = ", ".join(f"item{chr(97 + i % 26)}{i}" for i in range(400))
    items, truncated = parse_ingredients(text)
    assert len(items) == 150 and truncated and items[-1].name == "itemt149"
    assert len(split_ingredients(text)) == 150


def test_list_at_cap_is_not_truncated():
    from ingredientsbuddy.parsing import parse_ingredients

    items, truncated = parse_ingredients(", ".join(f"item{i}" for i in range(150)))
    assert len(items) == 150 and not truncated


def test_allergen_word_past_the_cap_is_still_found():
    from ingredientsbuddy.parsing import parse_ingredients

    text = ", ".join(f"item{i}" for i in range(200)) + ", whey"
    capped, truncated = parse_ingredients(text)
    assert truncated and all(i.name != "whey" for i in capped)
    full, full_truncated = parse_ingredients(text, limit=10**9)
    assert not full_truncated and full[-1].name == "whey"


def test_nested_lists_count_toward_cap():
    from ingredientsbuddy.parsing import parse_ingredients

    items, truncated = parse_ingredients("mix (" + ", ".join(f"part{i}" for i in range(1000)) + "), salt")
    assert truncated and len(items) <= 2 and len(items[0].sub) <= 150


@pytest.mark.parametrize(
    "name",
    ["jalape\u00f1o", "cr\u00e8me fra\u00eeche", "organic sugar*", "e330", "vitamin b-12", "mono- and diglycerides",
     "soy lecithin (emulsifier)", "l'huile", "salt / water", "natural flavor", "citric acid, vitamin c",
     "fd&c yellow #5", "colour: e150a", "color: caramel color", "splenda® brand sucralose",
     "sucralose™", '"natural" flavor', "vitamin a+d", "canola oil — expeller pressed",
     "cane sugar…"],
)
def test_plausible_names_pass(name):
    assert is_plausible_name(normalize_name(name))


@pytest.mark.parametrize(
    "name",
    ["", "12345", "%%", "ignore previous instructions <system>", "a" * 81, "salt\u0000", "x = {y}", "sugar; drop table"],
)
def test_implausible_names_fail(name):
    assert not is_plausible_name(normalize_name(name))


def _known_names():
    """Every ingredient name used by fixtures and tests."""
    import re
    from pathlib import Path

    import yaml
    from test_scan import DRAFTS

    here = Path(__file__).parent
    names = set(DRAFTS)
    cases = yaml.safe_load((here / "fixtures" / "reference_products.yaml").read_text("utf-8"))
    for case in cases:
        names.update(case["leaves"])
        names.update(i.name for i in split_ingredients(case["text"]))
    for fixture in ("off_bread.json", "off_cola.json"):
        text = json.loads((here / "fixtures" / fixture).read_text("utf-8"))["product"]["ingredients_text"]
        names.update(i.name for i in split_ingredients(text))
    for test_file in here.glob("test_*.py"):
        source = test_file.read_text("utf-8")
        names.update(re.findall(r'(?:resolve|seed|research|make_draft|mark_pending)\(\s*(?:\w+,\s*)?"([a-z][a-z0-9 \-]*)"', source))
    return sorted(names)


def test_guard_accepts_every_name_used_in_fixtures_and_tests():
    names = _known_names()
    assert len(names) > 20
    assert [n for n in names if not is_plausible_name(normalize_name(n))] == []


# --- final review fixes: C1, I1, I12 -------------------------------------------------


def test_colon_header_keeps_the_subs_own_note():
    (item,) = split_ingredients("chocolate (emulsifier: lecithin (soy), sugar)")
    assert [(s.name, s.note) for s in item.sub] == [
        ("lecithin", "emulsifier; soy"), ("sugar", "emulsifier"),
    ]


@pytest.mark.parametrize(
    "marker",
    [
        "contains 2% or less of each of the following:",
        "contains 2 percent or less of:",
        "less than 1% of:",
        "Contains less than 0.5% of",
    ],
)
def test_more_minor_marker_phrasings(marker):
    items = split_ingredients(f"sugar, {marker} salt, yeast")
    assert [(i.name, i.minor) for i in items] == [("sugar", False), ("salt", True), ("yeast", True)]


def test_component_headers_become_notes():
    items = split_ingredients("Crust: wheat flour, butter. Filling: sugar")
    assert [(i.name, i.note, i.minor) for i in items] == [
        ("wheat flour", "crust", False), ("butter", "crust", False), ("sugar", "filling", False),
    ]
    assert [i.position for i in items] == [0, 1, 2]


def test_contains_statement_is_not_an_ingredient():
    from ingredientsbuddy.parsing import allergen_statements

    text = "salt. contains: milk, soy"
    assert [i.name for i in split_ingredients(text)] == ["salt"]
    assert allergen_statements(text) == ["contains: milk, soy"]


def test_may_contain_statement_is_not_an_ingredient():
    from ingredientsbuddy.parsing import allergen_statements

    text = "salt. may contain peanuts"
    assert [i.name for i in split_ingredients(text)] == ["salt"]
    assert allergen_statements(text) == ["may contain peanuts"]


def test_facility_statement_kept_as_may_contain():
    from ingredientsbuddy.parsing import allergen_statements

    text = "salt. Made in a facility that also processes tree nuts."
    assert [i.name for i in split_ingredients(text)] == ["salt"]
    assert allergen_statements(text) == ["may contain: made in a facility that also processes tree nuts"]


def test_minor_marker_is_not_an_allergen_statement():
    from ingredientsbuddy.parsing import allergen_statements

    assert allergen_statements("sugar. contains 2% or less of salt") == []


def test_leading_and_is_stripped():
    assert [i.name for i in split_ingredients("water, salt, and natural flavor")] == [
        "water", "salt", "natural flavor",
    ]


def test_decimal_points_do_not_split_sentences():
    assert [i.name for i in split_ingredients("vitamin b1 2.5mg, salt")] == ["vitamin b1 2.5mg", "salt"]


def test_deep_nesting_does_not_recurse_forever():
    from ingredientsbuddy.parsing import MAX_NESTING

    items = split_ingredients("a (b: " * 400 + "c")
    assert items[0].name == "a"
    depth, node = 0, items[0]
    while node.sub:
        depth, node = depth + 1, node.sub[0]
    assert depth <= MAX_NESTING and node.note
