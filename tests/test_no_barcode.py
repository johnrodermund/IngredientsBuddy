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


# -- Task 2: matching and saving --------------------------------------------------------------

import pytest  # noqa: E402
from sqlalchemy import select  # noqa: E402

from ingredientsbuddy.models import LabelSubmission  # noqa: E402
from ingredientsbuddy.nobarcode import find_matches, save_no_barcode  # noqa: E402
from ingredientsbuddy.submissions import SavedFields, SubmissionRefused  # noqa: E402

SAUCE = "Tomatoes, vinegar, salt"


def fields(text=SAUCE, name="Mom's BBQ Sauce"):
    return SavedFields(name=name, brand="Mom's", size_text=None, ingredients_text=text,
                       serving_size_g=None, nutriments={}, category_tag=None)


def save(session, text=SAUCE, name="Mom's BBQ Sauce"):
    return save_no_barcode(session, fields(text, name), {"ingredients_text": text}, "claude-haiku-5-5", 0.0003,
                           "client", NOW)


def stored(session, code, names, name="Thing"):
    session.add(Product(barcode=code, name=name, ingredients_text=", ".join(names), source="user",
                        product_type="food", fetched_at=NOW, ingredient_names=sorted(names)))
    session.commit()


def test_save_creates_user_product_with_names_and_pending_submission(session):
    product = save(session)
    assert product.barcode == base_id(["salt", "tomatoes", "vinegar"])
    assert (product.source, product.product_type, product.name) == ("user", "food", "Mom's BBQ Sauce")
    assert product.ingredient_names == ["salt", "tomatoes", "vinegar"]
    sub = session.scalars(select(LabelSubmission)).one()
    assert (sub.barcode, sub.status) == (product.barcode, "pending")


def test_second_save_of_same_list_gets_suffix(session):
    first = save(session)
    second = save(session, name="Other Brand Ketchup")
    assert second.barcode == first.barcode + "-2"
    session.expire_all()
    assert session.get(Product, first.barcode).name == "Mom's BBQ Sauce"


def test_row_created_by_someone_else_first_is_never_filled(session):
    base = base_id(["salt", "tomatoes", "vinegar"])
    stored(session, base, ["salt", "tomatoes", "vinegar"], name="Saved a moment ago")
    product = save(session)
    assert product.barcode == base + "-2"
    session.expire_all()
    assert session.get(Product, base).name == "Saved a moment ago"


@pytest.mark.parametrize("text", ["[?], .", "  ", "Tomatoes, [?], salt"])
def test_unreadable_refused(session, text):
    with pytest.raises(SubmissionRefused) as e:
        save(session, text=text)
    assert e.value.reason == "unreadable_words"
    assert session.scalars(select(Product)).first() is None


def test_find_matches_exact_near_and_name(session):
    stored(session, "nb-aaaaaaaaaaaa", ["salt", "tomatoes", "vinegar"], name="Sauce A")
    stored(session, "nb-bbbbbbbbbbbb", ["a1", "b1", "c1", "d1", "e1", "f1"], name="Six")
    stored(session, "nb-cccccccccccc", ["zzz"], name="Mom's BBQ")
    stored(session, "0743659188728", ["salt", "tomatoes", "vinegar"], name="Has a barcode")
    codes = lambda names, name=None: [p.barcode for p in find_matches(session, names, name)]  # noqa: E731
    assert codes(["salt", "tomatoes", "vinegar"]) == ["nb-aaaaaaaaaaaa"]
    assert codes(["salt", "sugar", "tomatoes", "vinegar"]) == []  # 3 of 4 = 0.75
    assert codes(["a1", "b1", "c1", "d1", "e1"]) == ["nb-bbbbbbbbbbbb"]  # 5 of 6 = 0.83
    assert codes(["nothing"], "moms bbq!") == ["nb-cccccccccccc"]


def test_find_matches_exact_first_and_at_most_three(session):
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    for i in range(5):
        stored(session, f"nb-00000000000{i}", names[:9] + [f"x{i}"])
    stored(session, base_id(names), names)
    found = find_matches(session, names, None)
    assert len(found) == 3 and found[0].barcode == base_id(names)


def test_owner_edit_recomputes_names_but_keeps_id(session):
    from fakes import FakeBudget, FakeLLM
    from test_scan import DRAFTS, make_deps

    from ingredientsbuddy.submissions import update_pending

    product = save(session)
    code = product.barcode
    sub = session.scalars(select(LabelSubmission)).one()
    update_pending(session, sub.id, fields("Tomatoes, cider vinegar, salt"), make_deps(FakeLLM(DRAFTS), FakeBudget()))
    session.expire_all()
    edited = session.get(Product, code)
    assert edited.ingredient_names == ["cider vinegar", "salt", "tomatoes"]
