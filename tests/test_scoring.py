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
    assert score_product(BREAD_ITEMS, RULES).rules_version == "2026-11-25.3"


def test_position_weighting_comes_from_rules():
    assert (RULES.position_offset, RULES.minor_factor, RULES.sub_list_split) == (1.0, 0.25, "equal")
    from dataclasses import replace

    items = split_ingredients("a, b (c, d), contains 2% or less of: e")
    w = {p.name: x for p, x in leaf_weights(items, replace(RULES, position_offset=2.0, minor_factor=0.5))}
    assert w == {"a": 0.5, "c": pytest.approx(1 / 6), "d": pytest.approx(1 / 6), "e": pytest.approx(0.5 / 4)}


def test_unknown_sub_list_split_is_rejected(tmp_path):
    text = (Path(__file__).parent.parent / "src/ingredientsbuddy/scoring/rules.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "rules.yaml"
    bad.write_text(text.replace("sub_list: equal", "sub_list: positional"), encoding="utf-8")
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
