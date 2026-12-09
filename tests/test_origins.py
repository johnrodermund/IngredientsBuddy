"""Origin points and their accuracy ratings: Open Food Facts places, generic growing regions, numbering."""

from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from ingredientsbuddy import growing, places
from ingredientsbuddy.models import Product
from ingredientsbuddy.origins import (
    RATING_HELP,
    RATING_LABELS,
    generic_points,
    known_crop,
    off_points,
    product_origins,
    rating_for,
)
from ingredientsbuddy.parsing import ParsedIngredient
from ingredientsbuddy.source_checks import SourceLine
from ingredientsbuddy.types import IngredientInfo, ResolvedItem

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
STARCHES = ("corn", "wheat", "potato", "tapioca")
BASE = IngredientInfo(
    id=1, canonical_name="oats", step=1, role=None, step_reason=None, description=None,
    source_materials=("oats",), allergens=(), source_unclear=False, references=(), status="ai",
)


def item(name, sources, status="ai", iid=1, unclear=None):
    info = replace(
        BASE, id=iid, canonical_name=name,
        source_materials=tuple(sources), status=status,
        source_unclear=len(sources) > 1 if unclear is None else unclear,
    )
    return ResolvedItem(ParsedIngredient(name, name, 0, False), info, 1.0)


def line(state, sources, reviewed=False):
    return SourceLine(1, "maltodextrin", state, tuple(sources), (), reviewed, None, None)


def result_of(*items):
    return SimpleNamespace(items=list(items))


# -- ratings ------------------------------------------------------------------------------------


def test_rating_for():
    assert rating_for("web", "reviewed") == "confirmed"
    assert rating_for("web", "unreviewed") == "most_likely"
    assert rating_for("off") == "most_likely"
    assert rating_for("growing") == "generic"
    with pytest.raises(ValueError):
        rating_for("web", "rejected")
    with pytest.raises(ValueError):
        rating_for("web", None)
    with pytest.raises(ValueError):
        rating_for("label")  # type: ignore[arg-type]
    assert RATING_LABELS == {
        "confirmed": "Confirmed source", "most_likely": "Most likely", "expected": "Expected", "generic": "Generic",
    }
    assert set(RATING_HELP) == set(RATING_LABELS) and all(RATING_HELP.values())


# -- Open Food Facts places ------------------------------------------------------------------


def test_off_points():
    product = Product(barcode="1", manufacturing_places=["Plano", "Texas", "USA"], origins=["en:italy"])
    points = off_points(product)
    assert [p.subject for p in points] == ["Made in", "Made in", "Ingredients from"]
    assert [p.place for p in points] == [places.get("us-tx"), None, places.get("it")]
    plano = points[1]
    assert plano.place_name == "plano" and plano.rating == "most_likely" and plano.number is None
    assert points[0].place_name == "Texas" and all(p.evidence == "off" for p in points)
    assert all(p.rating == "most_likely" for p in points)


def test_off_points_null_columns():
    assert off_points(Product(barcode="1", origins=None, manufacturing_places=None)) == []


def test_off_points_junk():
    evil = "<script>x</script>"
    product = Product(
        barcode="1", manufacturing_places=None,
        origins=["Unknown", evil, "A" * 300, "Acme Inc. Minneapolis MN 55440 USA"],
    )
    points = off_points(product)
    assert [(p.subject, p.place_name, p.place, p.number) for p in points] == [("Ingredients from", evil, None, None)]


@pytest.mark.parametrize(
    "texts",
    [
        ["Distributed by Acme, Chicago, Illinois"],
        ["Distributed by Acme", "Chicago", "Illinois"],  # as off._places splits it on commas
        ["Chicago", "Illinois", "Packed for Acme Foods"],
        ["en:chicago", "en:illinois", "en:distributed-by-acme"],
    ],
)
def test_off_points_address_field_shows_nothing(texts):
    product = Product(barcode="1", manufacturing_places=texts, origins=["en:italy"])
    points = off_points(product)
    assert [(p.subject, p.place) for p in points] == [("Ingredients from", places.get("it"))]


def test_off_points_address_guard_is_per_field():
    product = Product(barcode="1", manufacturing_places=["Chicago", "Illinois"], origins=["Packed for Acme"])
    points = off_points(product)
    assert [(p.subject, p.place) for p in points] == [("Made in", places.get("us-il")), ("Made in", None)]


def test_off_points_short_leftover_dropped():
    # "Toronto, CA": CA is Canada here, but a two-letter leftover is never shown on its own
    product = Product(barcode="1", manufacturing_places=["xy", "Oz"], origins=None)
    assert off_points(product) == []


# -- known crop --------------------------------------------------------------------------------


def test_known_crop_single():
    assert known_crop(item("oats", ["oats"]), None) == "oats"


def test_known_crop_open_multi():
    assert known_crop(item("maltodextrin", STARCHES), line("open", STARCHES)) is None


def test_known_crop_label():
    malto = item("maltodextrin", STARCHES)
    assert known_crop(malto, line("label", ["corn"])) == "corn"
    oil = item("vegetable oil", ["soybeans", "canola", "palm"])
    assert known_crop(oil, line("label", ["soybeans", "canola"])) is None


def test_known_crop_web():
    malto = item("maltodextrin", STARCHES)
    assert known_crop(malto, line("web", ["corn"], reviewed=False)) is None
    assert known_crop(malto, line("web", ["corn"], reviewed=True)) == "corn"
    assert known_crop(malto, line("web", ["corn", "wheat"], reviewed=True)) is None


def test_known_crop_pending():
    for status in ("pending_research", "unresolvable", "unchecked"):
        assert known_crop(item("oats", ["oats"], status=status), None) is None


# -- generic points ----------------------------------------------------------------------------


def crops_of(points):
    return list(dict.fromkeys(p.subject for p in points))


def test_generic_points_caps():
    crops = ["corn", "wheat", "soybeans", "rice", "oats", "potatoes", "cassava"]
    items = [item(f"{c} thing", [c], iid=i + 1) for i, c in enumerate(crops)]
    points = generic_points(result_of(*items), {})
    assert crops_of(points) == [
        "Corn (corn thing)", "Wheat (wheat thing)", "Soybeans (soybeans thing)", "Rice (rice thing)",
        "Oats (oats thing)",
    ]
    assert len(points) == sum(len(growing.entry_for(c).places) for c in crops[:5])
    assert all(p.rating == "generic" and p.evidence == "growing" and p.url is None for p in points)
    corn = growing.entry_for("corn")
    assert [p.place for p in points[: len(corn.places)]] == list(corn.places)
    assert points[0].place_name == corn.places[0].name

    salt = item("salt", ["salt"], iid=50)  # no table entry: skipped, not counted
    twice = [
        salt,
        item("maltodextrin", STARCHES, iid=51),  # several crops, none stated: skipped
        item("corn syrup", ["corn"], iid=52),
        item("corn starch", ["maize"], iid=53),  # same entry as corn: skipped, not counted
        *(item(f"{c} thing", [c], iid=60 + i) for i, c in enumerate(["wheat", "soybeans", "rice", "oats"])),
        item("potato flakes", ["potatoes"], iid=70),
    ]
    assert crops_of(generic_points(result_of(*twice), {})) == [
        "Corn (corn syrup)", "Wheat (wheat thing)", "Soybeans (soybeans thing)", "Rice (rice thing)",
        "Oats (oats thing)",
    ]


def test_generic_subject_without_repeated_crop():
    points = generic_points(result_of(item("Corn", ["corn"], iid=1), item("rice flour", ["rice"], iid=2)), {})
    assert crops_of(points) == ["Corn", "Rice (rice flour)"]


def test_given_lines_are_used(session):
    malto = item("maltodextrin", STARCHES, iid=7)
    lines = {7: replace(line("label", ["corn"]), ingredient_id=7)}
    section = product_origins(session, Product(barcode="1"), result_of(malto), NOW, lines)
    assert crops_of(section.generic) == ["Corn (maltodextrin)"]


def test_generic_points_use_source_lines():
    malto = item("maltodextrin", STARCHES, iid=7)
    lines = {7: replace(line("label", ["corn"]), ingredient_id=7)}
    assert crops_of(generic_points(result_of(malto), lines)) == ["Corn (maltodextrin)"]


# -- the section -------------------------------------------------------------------------------


def test_numbering(session):
    product = Product(barcode="0743659188728", manufacturing_places=["Plano", "Texas"], origins=["en:italy"])
    result = result_of(item("corn syrup", ["corn"], iid=1))
    section = product_origins(session, product, result, NOW)
    assert [p.number for p in section.stated] == [1, None, 2]
    corn = growing.entry_for("corn")
    assert [p.number for p in section.generic] == list(range(3, 3 + len(corn.places)))
    assert section.checked_none_on is None and section.can_check is False
    world = section.maps[0]
    assert world.view == "world" and sorted(m.number for m in world.markers) == list(range(1, 3 + len(corn.places)))


def test_section_without_result_or_places(session):
    section = product_origins(session, Product(barcode="1", origins=None, manufacturing_places=None), None, NOW)
    assert section.stated == () and section.generic == () and section.maps == ()


# -- the explainer page's top crops -------------------------------------------------------------


def add_ingredients(session, *rows):
    from ingredientsbuddy.models import Ingredient

    for name, sources, seen, *status in rows:
        session.add(Ingredient(canonical_name=name, source_materials=list(sources), times_seen=seen,
                               status=status[0] if status else "ai"))
    session.commit()


def test_top_crops_skips_non_crops(session):
    from ingredientsbuddy.origins import top_crops

    add_ingredients(session, ("natural flavors", [], 9), ("carbonated water", ["water", "carbon dioxide"], 8),
                    ("oats", ["oats"], 3))
    top = top_crops(session)
    assert [(t.entry.crop, t.ingredients) for t in top] == [("oats", ("oats",))]
    view = top[0].view
    assert view.view == "world" and view.href == "/static/map-world.svg"
    assert [m.number for m in view.markers] == list(range(1, len(top[0].entry.places) + 1))
    assert {m.rating for m in view.markers} == {"generic"}


def test_top_crops_limit_and_grouping(session):
    from ingredientsbuddy.origins import top_crops

    names = [("corn starch", "corn"), ("wheat flour", "wheat"), ("soybean oil", "soybeans"),
             ("cane sugar", "sugar cane"), ("corn syrup", "corn"), ("beet sugar", "sugar beets"),
             ("rice flour", "rice"), ("rolled oats", "oats"), ("potato starch", "potatoes"),
             ("tapioca", "cassava"), ("palm oil", "oil palm"), ("canola oil", "canola")]
    add_ingredients(session, *((name, [crop], 100 - i) for i, (name, crop) in enumerate(names)))
    top = top_crops(session)
    assert [t.entry.crop for t in top] == ["corn", "wheat", "soybeans", "sugar cane", "sugar beets", "rice",
                                           "oats", "potatoes", "cassava"]
    assert top[0].ingredients == ("corn starch", "corn syrup")
    assert sum(len(t.ingredients) for t in top) == 10
    assert [t.entry.crop for t in top_crops(session, limit=2)] == ["corn", "wheat"]


def test_top_crops_skips_crop_without_entry(session):
    from ingredientsbuddy.origins import top_crops

    assert growing.entry_for("vanilla") is None
    names = [("vanilla extract", "vanilla"), *((f"oats {i}", "oats") for i in range(9)), ("corn syrup", "corn")]  # 10th
    add_ingredients(session, *((name, [crop], 100 - i) for i, (name, crop) in enumerate(names)))
    top = top_crops(session)
    assert [t.entry.crop for t in top] == ["oats", "corn"]
    assert all("vanilla extract" not in t.ingredients for t in top)
    assert sum(len(t.ingredients) for t in top) == 10 and top[1].ingredients == ("corn syrup",)


def test_top_crops_skips_pending(session):
    from ingredientsbuddy.origins import top_crops

    add_ingredients(session, ("corn syrup", ["corn"], 9, "pending_research"), ("rolled oats", ["oats"], 2, "reviewed"))
    assert [t.entry.crop for t in top_crops(session)] == ["oats"]
