"""Products with no barcode: the nb- id, matching and saving."""

from datetime import UTC, datetime, timedelta

from ingredientsbuddy.models import Product
from ingredientsbuddy.nobarcode import NB_RE, base_id, ingredient_names, is_nb_id
from ingredientsbuddy.off import normalize_barcode, thread_key
from ingredientsbuddy.products import get_product

NOW = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)


class NoOutsideCalls:
    """Stands in for the OFF and USDA clients: any use fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"outside lookup attempted: {name}")


def test_same_names_any_order_or_case_give_same_id():
    a = ingredient_names("Tomatoes, Vinegar, Salt.")
    b = ingredient_names("salt,  vinegar , tomatoes")
    assert a == b == ["salt", "tomatoes", "vinegar"] and base_id(a) == base_id(b)
    assert NB_RE.match(base_id(a)) and len(base_id(a)) == 15


def test_sub_ingredients_do_not_change_id():
    assert base_id(ingredient_names("sauce (water, sugar), salt")) == base_id(ingredient_names("sauce, salt"))


def test_is_nb_id():
    assert is_nb_id("nb-3f9a1c2b7d4e") and is_nb_id("nb-3f9a1c2b7d4e-2")
    assert not is_nb_id("0743659188728") and not is_nb_id("nb-xyz") and not is_nb_id("no-barcode")


def test_normalize_barcode_accepts_nb_ids():
    assert normalize_barcode("nb-3f9a1c2b7d4e") == ["nb-3f9a1c2b7d4e"]


def test_thread_key_keeps_nb_id_whole():
    assert thread_key("nb-3f9a1c2b7d4e") == "nb-3f9a1c2b7d4e"


def test_get_product_never_calls_outside_for_nb(session):
    session.add(Product(barcode="nb-3f9a1c2b7d4e", name="BBQ", ingredients_text="tomatoes, salt", source="user",
                        product_type="food", fetched_at=NOW - timedelta(days=400)))
    session.commit()
    found = get_product(session, NoOutsideCalls(), "nb-3f9a1c2b7d4e", NOW, fdc=NoOutsideCalls())
    assert found.status == "cached" and found.product.last_scanned_at == NOW
    missing = get_product(session, NoOutsideCalls(), "nb-000000000000", NOW, fdc=NoOutsideCalls())
    assert (missing.product, missing.status) == (None, "not_found")
