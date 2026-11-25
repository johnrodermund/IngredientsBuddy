from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from ingredientsbuddy.parsing import leaf_weights, split_ingredients
from ingredientsbuddy.scoring.engine import (
    ScoringItem,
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
        for leaf, weight in leaf_weights(split_ingredients(entry["text"])):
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
    assert score_product(BREAD_ITEMS, RULES).rules_version == "2026-11-25.1"


def test_estimate_nova():
    assert estimate_nova(["water", "sugar", "natural flavors"], MARKERS) == 4
    assert estimate_nova(["Wheat flour", "sugar"], MARKERS) == 3
    assert estimate_nova(["sugar", "salt"], MARKERS) == 2
    assert estimate_nova(["apples"], MARKERS) == 1
