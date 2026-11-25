from ingredientsbuddy.parsing import leaf_weights, normalize_name, split_ingredients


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
    assert items[0].sub[1].sub[0].name.startswith("emulsifier")
    assert items[-1].name == "milk"


def test_normalize():
    assert normalize_name(" Organic Cane Sugar* 12% ") == "cane sugar"


def test_leaf_weights_split_subs_and_minor():
    w = dict((p.name, round(x, 3)) for p, x in leaf_weights(split_ingredients("a (b, c), d, contains 2% or less of: e")))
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
    assert item.name == "salt" and item.sub == ()


def test_unbalanced_and_stray_brackets():
    assert [i.name for i in split_ingredients("a (b, c, d")] == ["a"]
    assert [s.name for s in split_ingredients("a (b, c, d")[0].sub] == ["b", "c", "d"]
    assert [i.name for i in split_ingredients("a), b]")] == ["a", "b"]
    assert [s.name for s in split_ingredients("a [b; c")[0].sub] == ["b", "c"]


def test_normalize_symbols():
    assert normalize_name("Salt & Pepper†.") == "salt and pepper"
