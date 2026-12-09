from dataclasses import replace

import pytest

from ingredientsbuddy.parsing import ParsedIngredient, parse_ingredients
from ingredientsbuddy.sourcing import is_eligible, stated_sources, unlisted_source
from ingredientsbuddy.types import IngredientInfo

MALTO = IngredientInfo(
    id=1,
    canonical_name="maltodextrin",
    step=None,
    role=None,
    step_reason=None,
    description=None,
    source_materials=("corn", "wheat", "potato", "tapioca"),
    allergens=(),
    source_unclear=True,
    references=(),
    status="draft",
)
OIL = replace(MALTO, id=2, canonical_name="vegetable oil", source_materials=("soybeans", "canola", "palm"))


def first(text: str) -> ParsedIngredient:
    return parse_ingredients(text)[0][0]


def test_stated_single():
    assert stated_sources(first("maltodextrin (corn)"), MALTO) == ("corn",)


def test_stated_and_or():
    assert stated_sources(first("vegetable oil (soybean and/or canola)"), OIL) == ("soybeans", "canola")


def test_stated_keeps_kb_order():
    assert stated_sources(first("maltodextrin (tapioca or corn)"), MALTO) == ("corn", "tapioca")


@pytest.mark.parametrize("text", [
    "maltodextrin (wheat free)", "maltodextrin (not from corn)", "maltodextrin (contains wheat)",
    "maltodextrin (non-gmo corn)", "maltodextrin (for texture)", "maltodextrin (rice)", "maltodextrin",
    "maltodextrin (corn) (for texture)", "maltodextrin (and)",
])
def test_no_match(text):
    assert stated_sources(first(text), MALTO) == ()


def test_header_is_not_a_source():
    malto = first("Corn: maltodextrin, salt")
    assert malto.name == "maltodextrin"
    assert malto.own_note == ""
    assert stated_sources(malto, MALTO) == ()


def test_header_plus_own_note():
    malto = first("Filling: maltodextrin (corn), salt")
    assert malto.note == "filling; corn"
    assert malto.own_note == "corn"
    assert stated_sources(malto, MALTO) == ("corn",)


@pytest.mark.parametrize("info", [
    replace(MALTO, source_unclear=False),
    replace(MALTO, source_materials=("corn",)),
    replace(MALTO, status="unchecked"),
    replace(MALTO, status="pending_research"),
    replace(MALTO, status="unresolvable"),
])
def test_not_eligible(info):
    assert not is_eligible(info)
    assert stated_sources(first("maltodextrin (corn)"), info) == ()
    assert unlisted_source(first("maltodextrin (rice)"), info) is None


def test_eligible():
    assert is_eligible(MALTO)


def test_unlisted_source():
    assert unlisted_source(first("maltodextrin (rice)"), MALTO) == "rice"
    assert unlisted_source(first("maltodextrin (wheat free)"), MALTO) is None
    assert unlisted_source(first("maltodextrin (corn)"), MALTO) is None
    assert unlisted_source(first("maltodextrin (not from corn)"), MALTO) is None
    assert unlisted_source(first("maltodextrin"), MALTO) is None


def test_old_result_json_loads():
    parsed = ParsedIngredient(**{"raw": "x", "name": "x", "position": 0, "minor": False,
                                 "sub": (), "unclear": False, "note": "corn"})
    assert parsed.own_note == ""
