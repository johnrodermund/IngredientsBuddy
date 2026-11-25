from ingredientsbuddy.allergens import ALLERGENS, check_allergens, normalize_source
from ingredientsbuddy.parsing import ParsedIngredient
from ingredientsbuddy.types import IngredientInfo, ResolvedItem


def item(name, sources=(), allergens=(), unclear=False, status="ai", note="", parsed_unclear=False):
    parsed = ParsedIngredient(
        raw=name, name=name, position=0, minor=False, unclear=parsed_unclear, note=note
    )
    info = IngredientInfo(
        id=1, canonical_name=name, step=None, role=None, step_reason=None, description=None,
        source_materials=tuple(sources), allergens=tuple(allergens), source_unclear=unclear,
        references=(), status=status,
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
