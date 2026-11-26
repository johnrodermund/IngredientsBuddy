from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from ingredientsbuddy.parsing import split_ingredients
from ingredientsbuddy.scoring.engine import (
    ScoringItem,
    effective_role,
    leaf_weights,
    load_rules,
    role_for,
    score_product,
)
from ingredientsbuddy.scoring.nova import estimate_nova, load_nova_markers

RULES = load_rules()
MARKERS = load_nova_markers()
FIXTURE = Path(__file__).parent / "fixtures" / "reference_products.yaml"


@dataclass
class Case:
    name: str
    items: list[ScoringItem]
    expected: int


def load_reference_products() -> list[Case]:
    cases = []
    for entry in yaml.safe_load(FIXTURE.read_text(encoding="utf-8")):
        items = []
        for leaf, weight in leaf_weights(split_ingredients(entry["text"]), RULES):
            step, role = entry["leaves"][leaf.name]
            items.append(ScoringItem(leaf.name, step, role, weight))
        cases.append(Case(entry["name"], items, entry["expected"]))
    return cases


CASES = load_reference_products()
BREAD_ITEMS = next(c.items for c in CASES if c.name == "bread")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_reference_products(case):
    assert score_product(case.items, RULES).score == case.expected


def test_bread_raw_matches_hand_computation():
    result = score_product(BREAD_ITEMS, RULES)
    assert result.raw == pytest.approx(0.789, abs=0.001)
    assert not result.provisional
    assert [n for n, _ in result.contributions] == [i.name for i in BREAD_ITEMS]


def test_unknown_items_make_score_provisional():
    items = [ScoringItem(f"i{n}", 2, "functional", 1.0) for n in range(4)]
    items.append(ScoringItem("mystery", None, None, 1.0))
    result = score_product(items, RULES)
    assert result.provisional is True
    assert result.score is not None
    assert [n for n, _ in result.contributions] == ["i0", "i1", "i2", "i3"]


def test_mostly_unknown_withholds_score():
    items = [ScoringItem("a", 2, "functional", 1.0),
             ScoringItem("b", None, None, 1.0),
             ScoringItem("c", None, None, 1.0)]
    result = score_product(items, RULES)
    assert result.score is None
    assert result.provisional is True


def test_empty_items():
    result = score_product([], RULES)
    assert (result.score, result.raw, result.provisional) == (None, None, False)


def test_single_ingredient_ignores_role():
    one = score_product([ScoringItem("x", 5, "cosmetic", 1.0)], RULES)
    assert one.raw == 4.0
    two = score_product([ScoringItem("x", 5, "cosmetic", 1.0),
                         ScoringItem("water", 1, None, 1.0)], RULES)
    assert two.raw == pytest.approx(3.0)


def test_role_override_by_category():
    assert role_for("citric acid", "functional", ["en:beverages", "en:sodas"], RULES) == "cosmetic"


def test_role_default_when_no_override():
    assert role_for("citric acid", "functional", ["en:breads"], RULES) == "functional"
    assert role_for("water", None, ["en:sodas"], RULES) is None


def test_most_specific_category_wins():
    from dataclasses import replace
    rules = replace(RULES, role_overrides={
        "en:beverages": {"citric acid": "cosmetic"},
        "en:juices": {"citric acid": "functional"},
    })
    assert role_for("citric acid", None, ["en:beverages", "en:juices"], rules) == "functional"


def test_rules_version_recorded():
    assert score_product(BREAD_ITEMS, RULES).rules_version == "2026-11-26.3"


def test_position_weighting_comes_from_rules():
    assert (RULES.position_offset, RULES.minor_factor, RULES.sub_list_split, RULES.sub_list_power) == (
        1.0, 0.25, "position", 2.0)
    from dataclasses import replace

    items = split_ingredients("a, b (c, d), contains 2% or less of: e")
    rules = replace(RULES, position_offset=2.0, minor_factor=0.5, sub_list_split="equal")
    w = {p.name: x for p, x in leaf_weights(items, rules)}
    assert w == {"a": 0.5, "c": pytest.approx(1 / 6), "d": pytest.approx(1 / 6), "e": pytest.approx(0.5 / 4)}


def test_sub_list_is_shared_by_order_like_the_main_list():
    from dataclasses import replace

    items = split_ingredients("a, b (c, d), contains 2% or less of: e")
    rules = replace(RULES, position_offset=2.0, minor_factor=0.5, sub_list_power=1.0)
    w = {p.name: x for p, x in leaf_weights(items, rules)}
    # b weighs 1/3; inside it c:d = 1/2 : 1/3, so c = 1/3 * 0.6 and d = 1/3 * 0.4
    assert w == {"a": 0.5, "c": pytest.approx(0.2), "d": pytest.approx(2 / 15), "e": pytest.approx(0.5 / 4)}


def test_enriched_flour_vitamins_weigh_little():
    items = split_ingredients(
        "enriched flour (wheat flour, niacin, reduced iron, thiamine mononitrate, riboflavin, folic acid), water"
    )
    w = {p.name: x for p, x in leaf_weights(items, RULES)}
    vitamins = sum(w[v] for v in ("niacin", "reduced iron", "thiamine mononitrate", "riboflavin", "folic acid"))
    assert w["wheat flour"] > 2 * vitamins * 0.95  # flour is about two thirds of enriched flour
    assert sum(w[k] for k in w if k != "water") == pytest.approx(1.0)  # still the parent's weight


def test_minor_items_inside_a_sub_list_are_scaled_down():
    items = split_ingredients("bread (flour, water, contains 2% or less of: salt, yeast), butter")
    w = {p.name: x for p, x in leaf_weights(items, RULES)}
    assert w["salt"] < w["water"] / 2


def test_unknown_sub_list_split_is_rejected(tmp_path):
    text = (Path(__file__).parent.parent / "src/ingredientsbuddy/scoring/rules.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "rules.yaml"
    bad.write_text(text.replace("sub_list: position", "sub_list: positional"), encoding="utf-8")
    with pytest.raises(ValueError, match="sub_list"):
        load_rules(bad)


def test_effective_role_prefers_canonical_name_and_reports_rule():
    tags = ["en:beverages", "en:sodas"]
    assert effective_role(["phosphoric acid", "e338"], "functional", tags, RULES) == ("cosmetic", "en:sodas")
    assert effective_role(["e338-x", "phosphoric acid"], "functional", tags, RULES) == ("cosmetic", "en:sodas")
    assert effective_role(["salt"], "functional", tags, RULES) == ("functional", None)


def test_estimate_nova():
    assert estimate_nova(["water", "sugar", "natural flavors"], MARKERS) == 4
    assert estimate_nova(["Wheat flour", "sugar"], MARKERS) == 3
    assert estimate_nova(["sugar", "salt"], MARKERS) == 2
    assert estimate_nova(["apples"], MARKERS) == 1


# --- Task 18: role_by_function ------------------------------------------------------------


def test_role_by_function_covers_every_function_with_a_known_role():
    from ingredientsbuddy.llm import PRIMARY_FUNCTIONS
    from ingredientsbuddy.scoring.engine import role_for_function

    rules = load_rules()
    assert set(rules.role_by_function) == set(PRIMARY_FUNCTIONS)
    assert set(rules.role_by_function.values()) <= set(rules.role_multiplier)
    assert all(role_for_function(f, rules) in ("functional", "cosmetic") for f in PRIMARY_FUNCTIONS)


@pytest.mark.parametrize(
    "function,role",
    [
        ("base_food", "functional"),  # owner: base ingredients are functional
        ("acidity_control", "functional"),  # owner: preserving acids (and their salts) are functional
        ("flavor", "cosmetic"),  # owner: sour acids are cosmetic
        ("preservative", "functional"), ("leavening", "functional"), ("fortification", "functional"),
        ("sweetener", "cosmetic"), ("emulsifier", "cosmetic"), ("thickener_stabilizer", "cosmetic"),
        ("anticaking", "cosmetic"), ("color", "cosmetic"),
    ],
)
def test_owner_rulings_are_encoded(function, role):
    from ingredientsbuddy.scoring.engine import role_for_function

    assert role_for_function(function, load_rules()) == role


def test_unknown_function_or_role_in_the_table_is_rejected(tmp_path):
    from ingredientsbuddy.scoring.engine import DEFAULT_RULES

    text = DEFAULT_RULES.read_text("utf-8").replace("flavor: cosmetic", "flavor: tasty")
    bad = tmp_path / "rules.yaml"
    bad.write_text(text, "utf-8")
    with pytest.raises(ValueError, match="flavor"):
        load_rules(bad)



def test_other_function_is_cosmetic_until_the_owner_rules():
    from ingredientsbuddy.scoring.engine import role_for_function

    assert role_for_function("other", load_rules()) == "cosmetic"


# --- nutrient caps: the nutrition panel limits how much of some ingredients there can be ----------

from ingredientsbuddy.scoring.engine import CapItem, cap_weights  # noqa: E402


def _shares(weights):
    total = sum(weights)
    return [w / total * 100 for w in weights]


def test_sodium_caps_salt_and_gives_the_excess_to_major_items():
    items = [CapItem(("peanuts",), 1.0, False), CapItem(("salt",), 0.5, False)]
    weights = cap_weights(items, {"sodium": 0.4}, RULES)
    assert sum(weights) == pytest.approx(1.5)  # weight is moved, not removed
    assert _shares(weights)[1] == pytest.approx(0.4 / 0.393, rel=1e-3)  # at most ~1.02% salt


def test_ingredients_sharing_a_nutrient_are_scaled_together():
    items = [CapItem(("flour",), 1.0, False), CapItem(("salt",), 0.5, False),
             CapItem(("sodium bicarbonate",), 0.25, False)]
    weights = cap_weights(items, {"sodium": 0.5}, RULES)
    shares = _shares(weights)
    assert shares[1] * 0.393 + shares[2] * 0.274 == pytest.approx(0.5, rel=1e-3)
    assert weights[1] / weights[2] == pytest.approx(2.0)  # same factor for both


def test_no_cap_without_the_nutrient_or_when_the_panel_allows_it():
    items = [CapItem(("peanuts",), 1.0, False), CapItem(("salt",), 0.5, False)]
    assert cap_weights(items, {}, RULES) == [1.0, 0.5]
    assert cap_weights(items, {"sodium": 20.0}, RULES) == [1.0, 0.5]


def test_minor_items_never_receive_the_excess():
    items = [CapItem(("water",), 1.0, False), CapItem(("sugar",), 0.5, False),
             CapItem(("xanthan gum",), 0.1, True)]
    weights = cap_weights(items, {"sugars": 1.0}, RULES)
    assert weights[2] <= 0.1  # never gains (and may be trimmed to the capped sugar)
    assert weights[0] > 1.0


def test_label_name_is_used_when_the_canonical_name_is_not_listed():
    items = [CapItem(("rice",), 1.0, False), CapItem(("table salt mix", "salt"), 0.5, False)]
    assert cap_weights(items, {"sodium": 0.1}, RULES)[1] < 0.5


def test_items_listed_after_a_capped_one_cannot_outweigh_it():
    # ketchup-like: the excess must not flow to the corn syrup listed after the capped sugar
    items = [CapItem(("tomato concentrate",), 1.0, False), CapItem(("vinegar",), 0.5, False),
             CapItem(("high fructose corn syrup",), 1 / 3, False), CapItem(("corn syrup",), 0.25, False),
             CapItem(("salt",), 0.2, False)]
    weights = cap_weights(items, {"sugars": 5.0}, RULES)
    assert weights[3] <= weights[2] + 1e-12 and weights[4] <= weights[2] + 1e-12
    assert weights[0] > 1.0 and weights[1] > 0.5  # only earlier items gain
    assert sum(weights) == pytest.approx(sum(i.weight for i in items))


def test_capped_first_ingredient_is_left_alone():
    items = [CapItem(("sugar",), 1.0, False), CapItem(("cocoa",), 0.5, False)]
    assert cap_weights(items, {"sugars": 10.0}, RULES) == [1.0, 0.5]


def test_caps_come_from_the_rules_file():
    sodium = RULES.nutrient_caps["sodium"]
    assert sodium["salt"] == pytest.approx(0.393) and sodium["sodium bicarbonate"] == pytest.approx(0.274)
    assert {"sugars", "fat"} <= set(RULES.nutrient_caps)


def test_only_known_items_receive_weight_so_the_score_is_not_withheld():
    items = [CapItem(("mystery puree",), 1.0, False, known=False), CapItem(("water",), 0.5, False),
             CapItem(("salt",), 1 / 3, False)]
    weights = cap_weights(items, {"sodium": 0.1}, RULES)
    assert weights[0] == 1.0 and weights[1] > 0.5


def test_no_cap_when_only_unknown_items_could_take_the_weight():
    items = [CapItem(("mystery puree",), 1.0, False, known=False), CapItem(("salt",), 0.5, False)]
    assert cap_weights(items, {"sodium": 0.1}, RULES) == [1.0, 0.5]


# --- I1: a panel value of 0, or one rounded down on the label, never zeroes ingredients out ---------

# The reviewer's fat-free dressing probe, weighted by position like leaf_weights does.
DRESSING = ["water", "vinegar", "soybean oil", "sugar", "salt", "xanthan gum", "natural flavor", "potassium sorbate"]


def _dressing():
    return [CapItem((name,), 1 / (p + RULES.position_offset), False) for p, name in enumerate(DRESSING)]


def test_a_zero_panel_limit_is_a_no_op():
    items = _dressing()
    assert cap_weights(items, {"fat": 0.0}, RULES) == [i.weight for i in items]


def test_a_rounded_down_limit_does_not_drive_later_items_to_zero():
    items = _dressing()
    weights = cap_weights(items, {"fat": 0.3}, RULES)
    oil = DRESSING.index("soybean oil")
    for k in range(oil + 1, len(items)):
        assert weights[k] >= items[k].weight * RULES.minor_factor - 1e-12
    assert sum(weights) == pytest.approx(sum(i.weight for i in items))


def test_label_rounding_floors_come_from_the_rules_file():
    assert RULES.nutrient_label_floors == {"fat": 0.5, "sugars": 0.5, "sodium": 0.005}
