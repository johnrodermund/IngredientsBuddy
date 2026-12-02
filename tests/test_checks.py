"""Research checks: each known research mistake, written as a code check (checks-v1)."""

import pytest
from fakes import make_draft

from ingredientsbuddy.checks import CHECKS, failures, run_checks


def failed(name, draft):
    return set(failures(run_checks(name, draft)))


def test_a_good_draft_passes_every_check():
    draft = make_draft("wheat flour", source_materials=["wheat"], allergens_definite=["wheat", "gluten"])
    results = run_checks("wheat flour", draft)
    assert set(results) == {c.__name__ for c in CHECKS}
    assert failures(results) == {}


def test_no_draft_fails_answered_only():
    assert failed("salt", None) == {"answered"}


def test_canonical_name_must_keep_the_source_word():
    draft = make_draft("lecithin", source_materials=["soybeans"], allergens_definite=["soybeans"])
    assert "keeps_source_words" in failed("soy lecithin", draft)
    msg = run_checks("soy lecithin", draft)["keeps_source_words"]
    assert "soy" in msg and "canonical_name" in msg


def test_allergen_word_in_the_name_must_be_flagged():
    draft = make_draft("whey protein", source_materials=["milk"])
    assert {"name_allergens_flagged", "source_allergens_flagged"} <= failed("whey protein", draft)
    possible = make_draft("whey protein", source_materials=["milk"], allergens_possible=["milk"])
    assert "name_allergens_flagged" not in failed("whey protein", possible)


@pytest.mark.parametrize("name", ["cream of tartar", "lactic acid", "buckwheat flour", "maltodextrin"])
def test_milk_sounding_and_lookalike_names_are_not_allergen_words(name):
    assert "name_allergens_flagged" not in failed(name, make_draft(name))


def test_almond_milk_needs_tree_nuts_not_milk():
    msg = run_checks("almond milk", make_draft("almond milk"))["name_allergens_flagged"]
    assert "tree_nuts" in msg and "milk (" not in msg


def test_oats_need_gluten_flagged_at_least_as_possible():
    assert "name_allergens_flagged" in failed("rolled oats", make_draft("rolled oats"))
    ok = make_draft("rolled oats", allergens_possible=["gluten"])
    assert "name_allergens_flagged" not in failed("rolled oats", ok)


def test_allergen_word_in_the_sources_must_be_flagged():
    draft = make_draft("dextrose", source_materials=["corn", "wheat"], source_unclear=True,
                       allergens_possible=["corn"])
    msg = run_checks("dextrose", draft)["source_allergens_flagged"]
    assert "wheat" in msg and "gluten" in msg


def test_wheat_brings_gluten_into_the_same_list():
    draft = make_draft("wheat starch", source_materials=["wheat"], allergens_definite=["wheat"],
                       allergens_possible=["gluten"])
    assert "wheat_brings_gluten" in failed("wheat starch", draft)
    maybe = make_draft("modified food starch", source_materials=["corn", "wheat"], source_unclear=True,
                       allergens_possible=["corn", "wheat", "gluten"])
    assert "wheat_brings_gluten" not in failed("modified food starch", maybe)


def test_unclear_source_allows_definite_only_when_every_source_carries_it():
    bad = make_draft("lecithin", source_materials=["soybeans", "sunflower seeds", "egg yolk"],
                     source_unclear=True, allergens_definite=["soybeans", "eggs"])
    assert "unclear_has_no_definite" in failed("lecithin", bad)
    good = make_draft("lecithin", source_materials=["soybeans", "sunflower seeds", "egg yolk"],
                      source_unclear=True, allergens_possible=["soybeans", "eggs"])
    assert "unclear_has_no_definite" not in failed("lecithin", good)


@pytest.mark.parametrize("name", ["salt", "baking soda", "citric acid", "niacin", "xanthan gum"])
def test_source_unclear_is_false_for_the_prompts_named_examples(name):
    draft = make_draft(name, source_materials=["a", "b"], source_unclear=True,
                       allergens_possible=["corn"] if name in ("citric acid", "xanthan gum") else [])
    assert "unclear_only_when_several_sources" in failed(name, draft)


def test_source_unclear_needs_more_than_one_source():
    one = make_draft("vegetable oil", source_materials=["soybeans"], source_unclear=True,
                     allergens_possible=["soybeans"])
    assert "unclear_only_when_several_sources" in failed("vegetable oil", one)
    undisclosed = make_draft("natural flavors", source_unclear=True)  # no sources listed: allowed
    assert "unclear_only_when_several_sources" not in failed("natural flavors", undisclosed)


def test_a_crashing_check_is_recorded_not_raised(monkeypatch):
    import ingredientsbuddy.checks as checks

    def broken(name, draft):
        raise RuntimeError("boom")

    monkeypatch.setattr(checks, "CHECKS", (*checks.CHECKS, broken))
    results = checks.run_checks("salt", make_draft("salt"))
    assert results["broken"].startswith("check crashed")
    assert "broken" not in checks.failures(results)  # a crash is not the model's mistake
