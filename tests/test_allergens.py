import pytest

from ingredientsbuddy.allergens import ALLERGENS, check_allergens, label_texts_of, normalize_source
from ingredientsbuddy.parsing import ParsedIngredient
from ingredientsbuddy.types import IngredientInfo, ResolvedItem


def item(name, sources=(), allergens=(), unclear=False, status="ai", note="", parsed_unclear=False, possible=()):
    parsed = ParsedIngredient(
        raw=name, name=name, position=0, minor=False, unclear=parsed_unclear, note=note
    )
    info = IngredientInfo(
        id=1, canonical_name=name, step=None, role=None, step_reason=None, description=None,
        source_materials=tuple(sources), allergens=tuple(allergens), source_unclear=unclear,
        references=(), status=status, allergens_possible=tuple(possible),
    )
    return ResolvedItem(parsed=parsed, info=info, weight=1.0)


def by_key(r):
    return {x.key: x.state for x in r.results}


def test_corn_found_via_source_of_dextrose():
    assert by_key(check_allergens([item("dextrose", sources=["corn"])], [], []))["corn"] == "contains"


def test_unclear_starch_is_may_contain_for_its_possible_sources():
    s = by_key(check_allergens(
        [item("modified food starch", sources=["corn", "wheat", "potato"], unclear=True)], [], []
    ))
    assert s["corn"] == s["wheat"] == "may_contain" and s["milk"] == "not_found"


def test_pending_ingredient_listed_unchecked():
    r = check_allergens([item("allulose", status="pending_research")], [], [])
    assert r.unchecked == ["allulose"]


def test_off_traces_is_may_contain():
    r = check_allergens([item("sugar", sources=["sugarcane"])], [], ["en:milk"])
    assert by_key(r)["milk"] == "may_contain"


def test_off_allergen_tag_is_contains():
    assert by_key(check_allergens([], ["en:gluten"], []))["gluten"] == "contains"


def test_never_safe_and_all_listed():
    r = check_allergens([item("water", sources=["water"])], [], [])
    assert len(r.results) == 11 and {x.state for x in r.results} == {"not_found"}


def test_contains_sorted_first():
    r = check_allergens([item("whey", sources=["milk"])], [], [])
    assert r.results[0].key == "milk"


def test_order_of_definitions():
    assert [a.key for a in ALLERGENS] == [
        "milk", "eggs", "fish", "shellfish", "tree_nuts", "peanuts", "wheat", "soybeans",
        "sesame", "gluten", "corn",
    ]


def test_results_group_order_keeps_allergen_order():
    r = check_allergens([item("x", sources=["milk", "wheat"])], [], ["en:eggs"])
    assert [(x.key, x.state) for x in r.results[:4]] == [
        ("milk", "contains"), ("wheat", "contains"), ("gluten", "contains"), ("eggs", "may_contain"),
    ]


def test_normalize_source():
    assert (normalize_source("Maize"), normalize_source("soy"), normalize_source("dairy")) == (
        "corn", "soybeans", "milk",
    )


def test_off_tag_mapping():
    s = by_key(check_allergens(
        [], ["en:crustaceans", "en:nuts", "en:sesame-seeds", "en:soybeans"], ["en:molluscs", "en:eggs"]
    ))
    assert s["shellfish"] == "contains" and s["tree_nuts"] == "contains"
    assert s["sesame"] == "contains" and s["soybeans"] == "contains" and s["eggs"] == "may_contain"
    assert s["wheat"] == "not_found" and s["gluten"] == "not_found"


def test_label_note_contains_milk():
    r = check_allergens([item("natural flavor", sources=["spices"], note="contains milk")], [], [])
    milk = next(x for x in r.results if x.key == "milk")
    assert milk.state == "contains"
    assert any("natural flavor" in b and "label note" in b for b in milk.because)


def test_label_note_wheat_flour_gives_wheat_and_gluten():
    r = check_allergens([item("enriched flour", sources=["grain"], note="wheat flour")], [], [])
    assert by_key(r)["wheat"] == "contains" and by_key(r)["gluten"] == "contains"


def test_note_may_contain():
    r = check_allergens([item("chocolate", sources=["cacao"], note="may contain peanuts")], [], [])
    assert by_key(r)["peanuts"] == "may_contain"


def test_name_match_plural_tolerant_and_boundary():
    r = check_allergens([item("egg whites", sources=["x"]), item("peanuts", sources=["x"])], [], [])
    assert by_key(r)["eggs"] == "contains" and by_key(r)["peanuts"] == "contains"
    assert by_key(check_allergens([item("popcorn kernel", sources=["x"])], [], []))["corn"] == "not_found"


def test_coconut_is_not_a_tree_nut():
    r = check_allergens([item("coconut oil", sources=["coconut"])], [], [])
    assert by_key(r)["tree_nuts"] == "not_found"


def test_plant_milk_and_cocoa_butter_are_not_dairy():
    r = check_allergens(
        [item("cocoa butter", sources=["cacao"]), item("almond milk", sources=["almond"])], [], []
    )
    assert by_key(r)["milk"] == "not_found" and by_key(r)["tree_nuts"] == "contains"


def test_dextrose_name_alone_is_not_corn():
    assert by_key(check_allergens([item("dextrose", sources=["sugar"])], [], []))["corn"] == "not_found"


def test_oats_is_possible_gluten_source_only():
    r = check_allergens([item("oat flour", sources=["oats"])], [], [])
    assert by_key(r)["gluten"] == "may_contain"


def test_unclear_with_no_sources_is_unchecked_and_parsed_unclear_counts():
    r = check_allergens(
        [item("natural flavors", unclear=True), item("spice", parsed_unclear=True)], [], []
    )
    assert r.unchecked == ["natural flavors", "spice"]
    r = check_allergens([item("flavor", sources=["wheat"], parsed_unclear=True)], [], [])
    assert by_key(r)["wheat"] == "may_contain"


def test_declared_allergens_and_synonym_sources():
    r = check_allergens([item("x", sources=["dairy"], allergens=["soy"])], [], [])
    assert by_key(r)["milk"] == "contains" and by_key(r)["soybeans"] == "contains"


def test_contains_beats_may_contain_and_because_is_readable():
    milk = check_allergens([item("whey", sources=["milk"])], [], ["en:milk"]).results[0]
    assert milk.state == "contains"
    assert any("whey" in b for b in milk.because) and any("traces" in b for b in milk.because)


def states_for(name="x", note="", **kw):
    return by_key(check_allergens([item(name, sources=["water"], note=note, **kw)], [], []))


@pytest.mark.parametrize("where", ["name", "note"])
@pytest.mark.parametrize(
    "text, expect, absent",
    [
        ("peanut butter", "peanuts", "milk"),
        ("almond butter", "tree_nuts", "milk"),
        ("cashew butter", "tree_nuts", "milk"),
        ("soy milk", "soybeans", "milk"),
        ("almond milk", "tree_nuts", "milk"),
        ("hazelnut milk", "tree_nuts", "milk"),
        ("cashew milk", "tree_nuts", "milk"),
    ],
)
def test_non_dairy_phrases_keep_their_own_allergen(where, text, expect, absent):
    s = states_for(**({"name": text} if where == "name" else {"note": text}))
    assert s[expect] == "contains" and s[absent] == "not_found"


@pytest.mark.parametrize("where", ["name", "note"])
@pytest.mark.parametrize("text", ["milk chocolate", "cream cheese", "buttermilk", "milkfat", "kefir"])
def test_dairy_phrases_contain_milk(where, text):
    s = states_for(**({"name": text} if where == "name" else {"note": text}))
    assert s["milk"] == "contains"


def test_oat_milk_keeps_possible_gluten():
    assert states_for(name="oat milk")["gluten"] == "may_contain"
    assert states_for(name="oat milk")["milk"] == "not_found"


def test_parent_label_texts_scanned():
    parent = ParsedIngredient(
        raw="milk chocolate (cocoa, sugar)", name="milk chocolate", position=0, minor=False,
        sub=(ParsedIngredient(raw="cocoa", name="cocoa", position=0, minor=False),
             ParsedIngredient(raw="sugar", name="sugar", position=1, minor=False)),
    )
    leaves = [item("cocoa", sources=["cacao"]), item("sugar", sources=["sugarcane"])]
    assert by_key(check_allergens(leaves, [], []))["milk"] == "not_found"
    r = check_allergens(leaves, [], [], label_texts=label_texts_of([parent]))
    milk = next(x for x in r.results if x.key == "milk")
    assert milk.state == "contains" and "label text: milk chocolate" in milk.because


def test_parent_note_contains_and_may_contain():
    parent = ParsedIngredient(
        raw="seasoning", name="seasoning", position=0, minor=False, note="contains milk",
        sub=(ParsedIngredient(raw="spices", name="spices", position=0, minor=False,
                              note="may contain peanuts"),),
    )
    texts = label_texts_of([parent])
    assert texts == ["seasoning", "contains milk", "spices", "may contain peanuts"]
    s = by_key(check_allergens([item("spices", sources=["spice"])], [], [], label_texts=texts))
    assert s["milk"] == "contains" and s["peanuts"] == "may_contain"


@pytest.mark.parametrize(
    "text, key",
    [
        ("buttermilk", "milk"), ("milk fat", "milk"), ("curd", "milk"), ("paneer", "milk"),
        ("cornmeal", "corn"), ("corn flour", "corn"), ("masa", "corn"), ("corn masa", "corn"),
        ("whole wheat flour", "wheat"), ("wholewheat flour", "wheat"), ("wheat-based", "wheat"),
        ("eggwhite", "eggs"), ("anchovies", "fish"), ("shellfish", "shellfish"), ("prawns", "shellfish"),
        ("krill oil", "shellfish"), ("squid ink", "shellfish"), ("langoustine", "shellfish"),
        ("vital gluten", "gluten"), ("tree nuts", "tree_nuts"), ("peanuts,", "peanuts"),
        ("EGGS", "eggs"), ("peaches and walnuts", "tree_nuts"),
    ],
)
def test_compound_words_and_plurals(text, key):
    assert states_for(name=text)[key] == "contains"


def test_bare_nuts_is_only_may_contain():
    assert states_for(name="nuts")["tree_nuts"] == "may_contain"
    assert states_for(name="nuts")["peanuts"] == "not_found"


def test_may_contain_marker_is_clause_scoped():
    s = states_for(name="x", note="May contain nuts. Contains wheat")
    assert s["wheat"] == "contains" and s["tree_nuts"] == "may_contain"
    s = states_for(name="x", note="may contain milk; contains soy")
    assert s["milk"] == "may_contain" and s["soybeans"] == "contains"


def test_definite_allergens_contain_even_when_source_unclear():
    # Task 18: definite means definite. Doubt belongs in allergens_possible, so source_unclear no
    # longer downgrades a declared (definite) allergen; source-material words still follow it.
    r = check_allergens([item("flavor", sources=["wheat"], allergens=["milk"], unclear=True)], [], [])
    assert by_key(r)["milk"] == "contains" and by_key(r)["wheat"] == "may_contain"
    r = check_allergens([item("caramel color", allergens=["corn"], unclear=True)], [], [])
    corn = next(x for x in r.results if x.key == "corn")
    assert corn.state == "contains" and corn.because == ["caramel color: declared allergen corn"]
    r = check_allergens([item("x", allergens=["nuts"], unclear=True)], [], [])
    assert by_key(r)["tree_nuts"] == "contains"


def test_declared_allergens_contain_when_source_clear():
    r = check_allergens([item("flavor", sources=["wheat"], allergens=["milk"])], [], [])
    assert by_key(r)["milk"] == "contains"


@pytest.mark.parametrize("text", ["hazelnut milk chocolate", "almond milk powder", "soy milk protein"])
def test_plant_milk_followed_by_dairy_product_word_still_milk(text):
    assert states_for(name=text)["milk"] == "contains"


def test_plain_plant_milk_still_not_dairy():
    s = states_for(name="almond milk")
    assert s["milk"] == "not_found" and s["tree_nuts"] == "contains"


@pytest.mark.parametrize("text", ["crustacean", "crustaceans", "mollusc", "molluscs", "mollusk", "mollusks"])
def test_shellfish_group_words(text):
    assert states_for(name=text)["shellfish"] == "contains"


def test_declared_nuts_is_definite_but_label_text_nuts_is_not():
    r = check_allergens([item("x", sources=["water"], allergens=["nuts"])], [], [])
    assert by_key(r)["tree_nuts"] == "contains"
    assert states_for(name="nuts")["tree_nuts"] == "may_contain"


def _leaf_items(text):
    from ingredientsbuddy.parsing import split_ingredients
    from ingredientsbuddy.scoring.engine import leaf_weights, load_rules

    parsed = split_ingredients(text)
    leaves = [item(p.name, sources=["x"], note=p.note) for p, _ in leaf_weights(parsed, load_rules())]
    return leaves, label_texts_of(parsed)


def test_colon_header_keeps_soy_note_for_allergens():
    leaves, texts = _leaf_items("chocolate (emulsifier: lecithin (soy), sugar)")
    s = by_key(check_allergens(leaves, [], [], label_texts=texts))
    assert s["soybeans"] == "contains"


# --- R31: real ingredients are never removed from the allergen check -------------------


def _label_check(text, sources=None):
    """Leaf items (sources from `sources`, else none) plus every label text, as scan.py does."""
    from ingredientsbuddy.parsing import allergen_statements, split_ingredients
    from ingredientsbuddy.scoring.engine import leaf_weights, load_rules

    sources = sources or {}
    parsed = split_ingredients(text)
    leaves = [item(p.name, sources=sources.get(p.name, ()), note=p.note)
              for p, _ in leaf_weights(parsed, load_rules())]
    return check_allergens(leaves, [], [], label_texts=label_texts_of(parsed) + allergen_statements(text))


@pytest.mark.parametrize(
    "marker",
    ["Contains 1% or less of:", "Contains less than 0.1% of", "Contains one or more of the following:",
     "Contains: 2% or less of"],
)
def test_contains_sub_list_allergens_and_unknown_sources(marker):
    r = _label_check(f"water, sugar. {marker} whey, lecithin, natural flavor.",
                     {"water": ["water"], "sugar": ["cane"], "lecithin": ["soybean"]})
    s = by_key(r)
    assert s["soybeans"] == "contains" and s["milk"] == "contains"
    assert "natural flavor" in r.unchecked


def test_facility_clause_keeps_the_ingredients_definite():
    s = by_key(_label_check("wheat flour, sugar, eggs, butter, manufactured in a facility that processes peanuts"))
    assert s["wheat"] == s["eggs"] == s["milk"] == "contains"
    assert s["peanuts"] == "may_contain"


def test_made_with_keeps_the_ingredients_definite():
    s = by_key(_label_check("Made with organic wheat flour, eggs, milk, sugar."))
    assert s["wheat"] == s["eggs"] == s["milk"] == "contains"


def test_may_also_contain_is_a_may_contain():
    s = by_key(_label_check("salt. May also contain peanuts."))
    assert s["peanuts"] == "may_contain"


# --- fix round 1: facility clauses and may-contain clauses stay narrow -----------------

FACILITY_STATES = [
    ("sugar, enriched flour, cocoa, soy lecithin, natural flavor, "
     "made on equipment that also processes peanuts, contains: milk, wheat, soy",
     {"milk": "contains", "wheat": "contains", "soybeans": "contains", "peanuts": "may_contain"}),
    ("enriched flour, sugar, made in a facility that also processes peanuts, contains: milk, eggs",
     {"milk": "contains", "eggs": "contains", "peanuts": "may_contain"}),
    ("flour, sugar, manufactured in a facility that processes peanuts, whey, salt",
     {"milk": "contains", "peanuts": "may_contain"}),
    ("enriched flour, sugar, manufactured on shared equipment with tree nuts, whey, soy lecithin",
     {"milk": "contains", "soybeans": "contains", "tree_nuts": "may_contain"}),
    # "peanut-free" still names peanuts: flagged as a possible source, never a definite one.
    ("sugar, flour, made in a peanut-free facility, whey, eggs",
     {"milk": "contains", "eggs": "contains", "peanuts": "may_contain"}),
]


@pytest.mark.parametrize("text, expected", FACILITY_STATES)
def test_facility_clause_states(text, expected):
    s = by_key(_label_check(text))
    assert {k: s[k] for k in expected} == expected


def test_may_contain_clause_stops_at_a_contains_statement():
    s = by_key(check_allergens([], [], [], label_texts=["may contain peanuts, contains: milk"]))
    assert s["milk"] == "contains" and s["peanuts"] == "may_contain"


def test_may_contain_list_still_covers_every_item():
    s = by_key(check_allergens([], [], [], label_texts=["may contain peanuts, tree nuts and milk"]))
    assert s["milk"] == s["tree_nuts"] == s["peanuts"] == "may_contain"


def _r34_cases():
    from test_parsing import R34_CASES

    return [(text, states) for text, _, _, states in R34_CASES]


@pytest.mark.parametrize("text, expected", _r34_cases())
def test_r34_named_allergens_are_contains(text, expected):
    s = by_key(_label_check(text))
    assert {k: s[k] for k in expected} == expected


# --- Task 18: definite and possible allergens ----------------------------------------------


def test_possible_allergens_are_may_contain():
    r = check_allergens(
        [item("lecithin", sources=["sunflower seeds"], possible=["soybeans", "eggs"], unclear=True)], [], []
    )
    s = by_key(r)
    assert s["soybeans"] == "may_contain" and s["eggs"] == "may_contain" and s["milk"] == "not_found"
    soy = next(x for x in r.results if x.key == "soybeans")
    assert soy.because == ["lecithin: possible allergen soybeans"]
    assert r.unchecked == []  # a possible allergen is information: the item was checked


def test_possible_allergens_stay_possible_even_when_source_is_clear():
    assert by_key(check_allergens([item("xanthan gum", possible=["corn"])], [], []))["corn"] == "may_contain"


def test_v2_keys_match_exactly_and_wheat_brings_gluten():
    s = by_key(check_allergens([item("wheat flour", allergens=["wheat", "tree_nuts"])], [], []))
    assert s["wheat"] == s["gluten"] == s["tree_nuts"] == "contains"
    s = by_key(check_allergens([item("starch", possible=["wheat", "tree_nuts", "soybeans"])], [], []))
    assert s["wheat"] == s["gluten"] == s["tree_nuts"] == s["soybeans"] == "may_contain"


def test_definite_beats_possible_for_the_same_allergen():
    s = by_key(check_allergens([item("x", allergens=["milk"]), item("y", possible=["milk"])], [], []))
    assert s["milk"] == "contains"


def test_label_text_backstop_still_works_alongside_possible_allergens():
    r = check_allergens([item("lecithin", possible=["soybeans"])], [], [], label_texts=["Contains: milk"])
    s = by_key(r)
    assert s["milk"] == "contains" and s["soybeans"] == "may_contain"



def test_undisclosed_source_stays_unchecked_even_with_partial_allergen_lists():
    r = check_allergens([item("natural flavors", unclear=True, allergens=["milk"], possible=["soybeans"])], [], [])
    assert r.unchecked == ["natural flavors"]  # still "could contain any allergen"
    s = by_key(r)
    assert s["milk"] == "contains" and s["soybeans"] == "may_contain"
    r = check_allergens([item("lecithin", sources=["soybeans"], unclear=True, possible=["soybeans"])], [], [])
    assert r.unchecked == []  # sources are known, just several


@pytest.mark.parametrize("text", ["milk thistle extract", "milk thistle", "Milk Thistle Seed Extract"])
def test_milk_thistle_is_a_plant_not_dairy(text):
    assert states_for(name=text)["milk"] == "not_found"


def test_milk_thistle_does_not_hide_real_milk_on_a_label():
    assert states_for(name="milk thistle extract, nonfat milk")["milk"] == "contains"


def test_research_checks_do_not_ask_milk_thistle_for_milk():
    from ingredientsbuddy.allergens import allergen_words

    assert allergen_words("milk thistle extract") == {}


# --- Label-stated source narrows may-contain flags (ingredient-source spec, rule B) ----


MALTO = {"sources": ("corn", "wheat", "potato", "tapioca"), "unclear": True, "status": "draft",
         "possible": ("wheat", "gluten", "corn")}
OIL = {"sources": ("soybeans", "canola", "palm"), "unclear": True, "status": "draft"}


def _stated_check(text, infos, label_texts=(), off_traces=()):
    """Leaves of `text` with research info per name (keyword args of `item`), plus every label
    text, as scan.py passes them."""
    from ingredientsbuddy.parsing import allergen_statements, split_ingredients
    from ingredientsbuddy.scoring.engine import leaf_weights, load_rules

    parsed = split_ingredients(text)
    leaves = []
    for p, _ in leaf_weights(parsed, load_rules()):
        info = item(p.name, **infos.get(p.name, {})).info
        leaves.append(ResolvedItem(parsed=p, info=info, weight=1.0))
    texts = label_texts_of(parsed) + allergen_statements(text) + list(label_texts)
    return check_allergens(leaves, [], list(off_traces), label_texts=texts)


def test_stated_corn_drops_wheat():
    r = _stated_check("maltodextrin (corn)", {"maltodextrin": MALTO})
    s = by_key(r)
    assert s["wheat"] == s["gluten"] == "not_found"
    assert s["corn"] == "contains"
    corn = next(x for x in r.results if x.key == "corn")
    assert "maltodextrin: source stated on label (corn)" in corn.because


def test_unstated_keeps_all_may():
    s = by_key(_stated_check("maltodextrin", {"maltodextrin": MALTO}))
    assert s["wheat"] == s["gluten"] == s["corn"] == "may_contain"


def test_other_ingredient_keeps_wheat():
    s = by_key(_stated_check("maltodextrin (corn), wheat flour", {"maltodextrin": MALTO}))
    assert s["wheat"] == "contains"


def test_statement_keeps_wheat():
    s = by_key(_stated_check("maltodextrin (corn)", {"maltodextrin": MALTO}, label_texts=["contains wheat"]))
    assert s["wheat"] == "contains"


def test_off_traces_keep_wheat():
    s = by_key(_stated_check("maltodextrin (corn)", {"maltodextrin": MALTO}, off_traces=["en:gluten"]))
    assert s["gluten"] == "may_contain"


def test_definite_allergens_never_dropped():
    s = by_key(_stated_check("maltodextrin (corn)", {"maltodextrin": {**MALTO, "allergens": ("milk",)}}))
    assert s["milk"] == "contains"


def test_unlinked_possible_kept():
    info = {**MALTO, "possible": ("wheat", "gluten", "corn", "sesame")}
    s = by_key(_stated_check("maltodextrin (corn)", {"maltodextrin": info}))
    assert s["sesame"] == "may_contain"
    assert s["wheat"] == "not_found"


def test_and_or_soy_is_contains():
    s = by_key(_stated_check("vegetable oil (soybean and/or canola)", {"vegetable oil": OIL}))
    assert s["soybeans"] == "contains"


def test_not_eligible_not_narrowed():
    info = {"sources": ("soybeans", "wheat"), "unclear": False, "status": "draft"}
    s = by_key(_stated_check("soy sauce (soybeans)", {"soy sauce": info}))
    assert s["wheat"] == "contains"
