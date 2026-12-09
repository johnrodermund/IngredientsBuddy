import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from sqlalchemy import func, select

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.models import Product, WantedBarcode
from ingredientsbuddy.off import OffClient, OffUnavailable, normalize_barcode
from ingredientsbuddy.products import get_product, recheck_wanted

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)
FIXTURES = Path(__file__).parent / "fixtures"
URL = "https://world.openfoodfacts.org/api/v2/product/{}.json"


@pytest.fixture
def settings():
    return get_settings()


@pytest.fixture
def client(settings):
    return OffClient(settings)


@pytest.fixture
def off_mock():
    with respx.mock(assert_all_called=False) as router:

        def register(barcode, fixture, **patch):
            route = router.get(URL.format(barcode))
            if fixture is None:
                route.mock(return_value=httpx.Response(404, json={"status": 0}))
                return route
            data = json.loads((FIXTURES / fixture).read_text())
            data["product"].update(patch)
            route.mock(return_value=httpx.Response(200, json=data))
            return route

        register.router = router
        yield register


def test_upc12_falls_back_to_ean13(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json")
    off_mock("012345678905", None)
    r = get_product(session, client, "012345678905", NOW)
    assert r.status == "fetched" and r.product.barcode == "0012345678905"
    assert r.product.ingredients_text.startswith("Whole wheat flour")
    assert r.product.off_categories[-1] == "en:sandwich-breads"
    assert r.product.serving_quantity == 28
    assert r.product.last_scanned_at == NOW


def test_cached_product_not_refetched_until_90_days(session, client, off_mock):
    route = off_mock("0012345678905", "off_bread.json")
    assert get_product(session, client, "0012345678905", NOW).status == "fetched"
    later = get_product(session, client, "0012345678905", NOW + timedelta(days=89))
    assert later.status == "cached" and route.call_count == 1
    assert later.product.last_scanned_at == NOW + timedelta(days=89)
    # a 12-digit scan of a cached EAN-13 product is also a cache hit
    assert get_product(session, client, "012345678905", NOW + timedelta(days=89)).status == "cached"
    assert route.call_count == 1
    refreshed = get_product(session, client, "0012345678905", NOW + timedelta(days=91))
    assert refreshed.status == "refreshed"
    assert route.call_count == 2


def test_refresh_clears_result_only_when_data_changed(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json")
    p = get_product(session, client, "0012345678905", NOW).product
    p.result, p.rules_version = {"score": 3}, "v1"
    session.commit()
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=91))
    assert r.status == "refreshed" and r.product.result == {"score": 3}
    assert r.product.rules_version == "v1"

    off_mock("0012345678905", "off_bread.json", ingredients_text_en="Flour, water.")
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=200))
    assert r.product.ingredients_text == "Flour, water."
    assert r.product.result is None and r.product.rules_version is None


def test_not_found_records_wanted(session, client, off_mock):
    off_mock("0000000000017", None)
    assert get_product(session, client, "0000000000017", NOW).status == "not_found"
    assert session.get(WantedBarcode, "0000000000017").times_requested == 1
    assert get_product(session, client, "0000000000017", NOW).status == "not_found"
    session.expire_all()
    row = session.get(WantedBarcode, "0000000000017")
    assert row.times_requested == 2 and row.reason == "not_found"


def test_status_zero_with_http_200_is_not_found(session, client, off_mock):
    off_mock.router.get(URL.format("0000000000017")).mock(
        return_value=httpx.Response(200, json={"status": 0, "code": "0000000000017"})
    )
    assert get_product(session, client, "0000000000017", NOW).status == "not_found"


def test_no_ingredients_stored_and_wanted(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="")
    r = get_product(session, client, "0012345678905", NOW)
    assert r.status == "no_ingredients" and r.product.ingredients_text is None
    assert session.get(Product, "0012345678905") is not None
    assert session.get(WantedBarcode, "0012345678905").reason == "no_ingredients"


def test_ingredients_fall_back_to_untranslated_text(session, client, off_mock):
    off_mock("0049000028911", "off_cola.json", ingredients_text_en="", ingredients_text="Water.")
    assert get_product(session, client, "0049000028911", NOW).product.ingredients_text == "Water."


def test_server_error_raises_and_records_nothing(session, client, off_mock):
    off_mock.router.get(URL.format("0049000028911")).mock(return_value=httpx.Response(503))
    with pytest.raises(OffUnavailable):
        get_product(session, client, "0049000028911", NOW)
    assert session.scalars(select(WantedBarcode)).all() == []


def test_network_error_raises(session, client, off_mock):
    off_mock.router.get(URL.format("0049000028911")).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(OffUnavailable):
        get_product(session, client, "0049000028911", NOW)
    assert session.scalars(select(WantedBarcode)).all() == []


def test_user_agent_sent(client, settings, off_mock):
    route = off_mock("0049000028911", "off_cola.json")
    assert client.fetch("0049000028911").nova_group == 4
    request = route.calls.last.request
    assert request.headers["User-Agent"] == settings.off_user_agent
    assert "fields=" in str(request.url)


def test_bad_barcode_rejected():
    with pytest.raises(ValueError):
        normalize_barcode("12ab")
    with pytest.raises(ValueError):
        normalize_barcode("123456789")


def test_normalize_barcode_candidates():
    assert normalize_barcode("0 12345-678905") == ["012345678905", "0012345678905"]
    assert normalize_barcode("0049000028911") == ["0049000028911"]


def test_recheck_wanted_resolves_and_stamps(session, client, off_mock):
    off_mock("0049000028911", "off_cola.json")
    off_mock("0000000000017", None)
    old = NOW - timedelta(days=8)
    session.add_all(
        [
            WantedBarcode(
                barcode="0049000028911", reason="not_found", first_seen=old, last_seen=old
            ),
            WantedBarcode(
                barcode="0000000000017", reason="not_found", first_seen=old, last_seen=old
            ),
            WantedBarcode(
                barcode="0000000000024", reason="not_found", first_seen=NOW, last_seen=NOW
            ),
        ]
    )
    session.commit()
    assert recheck_wanted(session, client, NOW) == 1
    session.expire_all()
    assert session.get(WantedBarcode, "0049000028911") is None
    assert session.get(Product, "0049000028911").ingredients_text.startswith("Carbonated water")
    assert session.get(WantedBarcode, "0000000000017").last_seen == NOW
    assert session.get(WantedBarcode, "0000000000024") is not None


def test_throttled_response_is_unavailable_not_not_found(session, client, off_mock):
    off_mock.router.get(URL.format("0049000028911")).mock(
        return_value=httpx.Response(429, json={"status": 0, "status_verbose": "slow down"})
    )
    with pytest.raises(OffUnavailable):
        get_product(session, client, "0049000028911", NOW)
    assert session.scalars(select(WantedBarcode)).all() == []


def test_non_object_json_is_unavailable(client, off_mock):
    off_mock.router.get(URL.format("0049000028911")).mock(
        return_value=httpx.Response(200, json=["nope"])
    )
    with pytest.raises(OffUnavailable):
        client.fetch("0049000028911")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_serving_quantity_rejects_nan_and_inf(client, off_mock, bad):
    off_mock("0049000028911", "off_cola.json", serving_quantity=bad)
    assert client.fetch("0049000028911").serving_quantity is None


def test_cached_product_without_ingredients_stays_no_ingredients(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="")
    assert get_product(session, client, "0012345678905", NOW).status == "no_ingredients"
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=1))
    assert r.status == "no_ingredients" and r.product.ingredients_text is None
    session.expire_all()
    assert session.get(WantedBarcode, "0012345678905").times_requested == 2


@pytest.mark.parametrize(
    "failure",
    [httpx.Response(503), httpx.ConnectError("down")],
    ids=["503", "connect-error"],
)
def test_failed_refresh_leaves_product_untouched(session, client, off_mock, failure):
    off_mock("0012345678905", "off_bread.json")
    p = get_product(session, client, "0012345678905", NOW).product
    p.result = {"score": 3}
    session.commit()
    route = off_mock.router.get(URL.format("0012345678905"))
    if isinstance(failure, Exception):
        route.mock(side_effect=failure)
    else:
        route.mock(return_value=failure)
    # OFF down: the stored product is served as it is (not refreshed, not restamped)
    assert get_product(session, client, "0012345678905", NOW + timedelta(days=91)).status == "cached"
    session.expire_all()
    p = session.get(Product, "0012345678905")
    assert p.result == {"score": 3} and p.fetched_at == NOW
    assert session.scalars(select(WantedBarcode)).all() == []


def test_stale_product_gone_from_off_is_restamped(session, client, off_mock):
    route = off_mock("0012345678905", "off_bread.json")
    get_product(session, client, "0012345678905", NOW)
    later = NOW + timedelta(days=91)
    off_mock("0012345678905", None)
    r = get_product(session, client, "0012345678905", later)
    assert r.status == "cached" and r.product.fetched_at == later
    assert get_product(session, client, "0012345678905", later + timedelta(days=1)).status == (
        "cached"
    )
    assert route.call_count == 2  # initial fetch + one refresh attempt; no call on the next scan


def test_found_product_clears_existing_wanted_row(session, client, off_mock):
    old = NOW - timedelta(days=3)
    session.add(
        WantedBarcode(barcode="012345678905", reason="not_found", first_seen=old, last_seen=old)
    )
    session.commit()
    off_mock("0012345678905", "off_bread.json")
    off_mock("012345678905", None)
    assert get_product(session, client, "012345678905", NOW).status == "fetched"
    session.expire_all()
    assert session.get(WantedBarcode, "012345678905") is None


def test_recheck_wanted_stops_cleanly_when_off_unavailable(session, client, off_mock):
    off_mock("0049000028911", "off_cola.json")
    off_mock.router.get(URL.format("0000000000017")).mock(return_value=httpx.Response(503))
    old = NOW - timedelta(days=9)
    newer = NOW - timedelta(days=8)
    session.add_all(
        [
            WantedBarcode(barcode="0049000028911", reason="not_found", first_seen=old, last_seen=old),
            WantedBarcode(
                barcode="0000000000017", reason="not_found", first_seen=newer, last_seen=newer
            ),
        ]
    )
    session.commit()
    assert recheck_wanted(session, client, NOW) == 1
    session.expire_all()
    assert session.get(WantedBarcode, "0049000028911") is None
    assert session.get(Product, "0049000028911") is not None
    assert session.get(WantedBarcode, "0000000000017").last_seen == newer


def test_product_type_fetched_requested_and_stored(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json", product_type=" PetFood ")
    route = off_mock.router.routes[-1]
    assert client.fetch("0012345678905").product_type == "petfood"
    assert "product_type" in route.calls.last.request.url.params["fields"].split(",")
    p = get_product(session, client, "0012345678905", NOW).product
    session.refresh(p)
    assert p.product_type == "petfood"


def test_missing_or_odd_product_type_is_none(client, off_mock):
    off_mock("0012345678905", "off_bread.json")
    assert client.fetch("0012345678905").product_type is None
    off_mock("0012345678905", "off_bread.json", product_type=5)
    assert client.fetch("0012345678905").product_type is None


# --- Task 17: product image --------------------------------------------------------------


def test_front_image_fetched_requested_and_stored(session, client, off_mock):
    url = "https://images.openfoodfacts.org/images/products/front.200.jpg"
    off_mock("0012345678905", "off_bread.json", image_front_small_url=url, image_front_url="https://x/y.jpg")
    route = off_mock.router.routes[-1]
    assert client.fetch("0012345678905").image_url == url
    fields = route.calls.last.request.url.params["fields"].split(",")
    assert "image_front_small_url" in fields and "image_front_url" in fields
    p = get_product(session, client, "0012345678905", NOW).product
    session.refresh(p)
    assert p.image_url == url


def test_front_image_falls_back_and_ignores_non_strings(client, off_mock):
    off_mock("0012345678905", "off_bread.json", image_front_url="https://images.openfoodfacts.org/f.jpg")
    assert client.fetch("0012345678905").image_url == "https://images.openfoodfacts.org/f.jpg"
    off_mock("0012345678905", "off_bread.json", image_front_small_url=5)
    assert client.fetch("0012345678905").image_url is None


# --- M7: two first scans of one new barcode at the same moment both succeed ---------------------


def test_concurrent_first_scans_of_a_new_barcode(engine, session):
    import threading

    from sqlalchemy.orm import Session as OrmSession

    from ingredientsbuddy.off import OffProduct

    code = "0012345678905"
    barrier = threading.Barrier(2)

    class RacingOff:
        def fetch(self, barcode):  # both lookups have missed the cache before either inserts
            barrier.wait()
            return OffProduct(barcode=code, name="Bread", brand=None, ingredients_text="flour, water")

    results, errors = [], []

    def worker():
        try:
            with OrmSession(engine) as s:
                r = get_product(s, RacingOff(), code, NOW)
                results.append((r.status, r.product.barcode, r.product.name))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(results) == [("fetched", code, "Bread")] * 2
    assert session.scalar(select(func.count()).select_from(Product)) == 1


# --- USDA FoodData Central fallback (Task 3) ---

from ingredientsbuddy.fdc import FDC_SEARCH_URL, FdcClient  # noqa: E402


def _usda_food(gtin="0012345678905", ingredients="USDA FLOUR, WATER", **extra):
    food = {
        "gtinUpc": gtin,
        "description": "USDA BREAD",
        "brandOwner": "USDA Owner",
        "ingredients": ingredients,
        "servingSize": 28,
        "servingSizeUnit": "g",
        "foodCategory": "Breads & Buns",
        "publishedDate": "2024-01-01",
        "foodNutrients": [{"nutrientNumber": "307", "unitName": "MG", "value": 400}],
    }
    food.update(extra)
    return food


@pytest.fixture
def fdc(settings):
    return FdcClient(settings.model_copy(update={"fdc_api_key": "test-key"}))


@pytest.fixture
def fdc_mock(off_mock):
    """Answers FDC searches with the registered foods (FDC search is full-text: every food, every query)."""
    foods: list[dict] = []
    route = off_mock.router.get(FDC_SEARCH_URL).mock(
        side_effect=lambda request: httpx.Response(200, json={"foods": foods})
    )

    def register(*new_foods):
        foods.extend(new_foods)
        return route

    register.route = route
    return register


def test_off_complete_never_calls_fdc(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", "off_bread.json")
    route = fdc_mock(_usda_food())
    r = get_product(session, client, "0012345678905", NOW, fdc=fdc)
    assert r.status == "fetched" and r.product.source == "off"
    assert not route.called


def test_not_in_off_found_in_usda(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    fdc_mock(_usda_food())
    r = get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert r.status == "fetched"
    assert r.product.source == "usda"
    assert r.product.ingredients_text == "USDA FLOUR, WATER"
    assert r.product.off_categories == ["en:cereals-and-potatoes", "en:breads"]
    assert r.product.nutriments["sodium_100g"] == pytest.approx(0.4)
    assert session.scalar(select(func.count()).select_from(WantedBarcode)) == 0


def test_off_without_ingredients_filled_from_usda(session, client, off_mock, fdc, fdc_mock):
    off_mock(
        "0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="", nova_group=3
    )
    fdc_mock(_usda_food())
    r = get_product(session, client, "0012345678905", NOW, fdc=fdc)
    assert r.status == "fetched"
    p = r.product
    assert p.source == "off+usda"
    assert p.ingredients_text == "USDA FLOUR, WATER"
    assert p.off_categories[-1] == "en:sandwich-breads"  # OFF's categories kept
    assert p.nova_group == 3 and p.name != "Usda Bread"  # OFF's other fields kept
    assert p.nutriments == {"sodium_100g": pytest.approx(0.4)}


def test_off_without_categories_takes_usda_categories(session, client, off_mock, fdc, fdc_mock):
    off_mock(
        "0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="",
        categories_hierarchy=[],
    )
    fdc_mock(_usda_food())
    p = get_product(session, client, "0012345678905", NOW, fdc=fdc).product
    assert p.off_categories == ["en:cereals-and-potatoes", "en:breads"]


def test_usda_without_ingredients_stays_wanted(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    fdc_mock(_usda_food(ingredients=""))
    r = get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert r.status == "not_found" and r.product is None
    assert session.get(WantedBarcode, "0012345678905") is None
    assert session.scalar(select(func.count()).select_from(WantedBarcode)) == 1


def test_fdc_down_scan_unchanged(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="")
    fdc_mock.route.mock(return_value=httpx.Response(500, json={}))
    r = get_product(session, client, "0012345678905", NOW, fdc=fdc)
    assert r.status == "no_ingredients" and r.product.source == "off"
    assert session.get(WantedBarcode, "0012345678905").reason == "no_ingredients"


def test_stale_usda_product_refetched_from_usda(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    fdc_mock(_usda_food(ingredients="OLD"))
    get_product(session, client, "012345678905", NOW - timedelta(days=91), fdc=fdc)
    product = session.get(Product, "0012345678905")
    product.result = {"stale": True}
    session.commit()
    fdc_mock.route.side_effect = lambda request: httpx.Response(
        200, json={"foods": [_usda_food(ingredients="NEW RECIPE")]}
    )
    r = get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert r.status == "refreshed"
    assert r.product.ingredients_text == "NEW RECIPE" and r.product.result is None


def test_recheck_wanted_resolves_via_usda(session, client, off_mock, fdc, fdc_mock):
    session.add(
        WantedBarcode(
            barcode="0012345678905", reason="not_found",
            first_seen=NOW - timedelta(days=10), last_seen=NOW - timedelta(days=8),
        )
    )
    session.commit()
    off_mock("0012345678905", None)
    fdc_mock(_usda_food())
    assert recheck_wanted(session, client, NOW, fdc=fdc) == 1
    assert session.get(WantedBarcode, "0012345678905") is None
    assert session.get(Product, "0012345678905").source == "usda"


# --- final review fixes ---


def test_12_digit_miss_makes_three_fdc_requests(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    route = fdc_mock()
    get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert route.call_count == 3


def test_fdc_timeout_costs_one_request_per_scan(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    fdc_mock.route.mock(side_effect=httpx.ReadTimeout("slow"))
    assert get_product(session, client, "012345678905", NOW, fdc=fdc).status == "not_found"
    assert fdc_mock.route.call_count == 1


def test_stale_merged_product_survives_fdc_failure(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="")
    fdc_mock(_usda_food())
    get_product(session, client, "0012345678905", NOW - timedelta(days=91), fdc=fdc)
    assert session.get(Product, "0012345678905").source == "off+usda"
    fdc_mock.route.side_effect = None
    fdc_mock.route.mock(return_value=httpx.Response(429, json={}))
    fresh_client = FdcClient(fdc._settings)  # no pause carried over from the first scan
    r = get_product(session, client, "0012345678905", NOW, fdc=fresh_client)
    assert r.status == "cached"
    assert r.product.ingredients_text == "USDA FLOUR, WATER" and r.product.source == "off+usda"


def test_cached_no_ingredients_product_filled_from_usda(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="")
    get_product(session, client, "0012345678905", NOW, fdc=None)  # stored before USDA was on
    fdc_mock(_usda_food())
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=1), fdc=fdc)
    assert r.status == "refreshed"
    assert r.product.ingredients_text == "USDA FLOUR, WATER"
    assert r.product.source == "off+usda" and r.product.result is None
    assert session.get(WantedBarcode, "0012345678905") is None


def test_merge_keeps_off_nutrition_and_serving_when_usda_lacks_them(
    session, client, off_mock, fdc, fdc_mock
):
    off_mock(
        "0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="",
        nutriments={"sugars_100g": 4.0}, serving_quantity=28,
    )
    fdc_mock(_usda_food(foodNutrients=[], servingSizeUnit="oz"))
    p = get_product(session, client, "0012345678905", NOW, fdc=fdc).product
    assert p.source == "off+usda"
    assert p.nutriments == {"sugars_100g": 4.0}
    assert p.serving_quantity == 28


# --- Open Food Facts down: USDA for new barcodes, stored data for stale ones ---


def _off_down(off_mock, *barcodes):
    for b in barcodes:
        off_mock.router.get(URL.format(b)).mock(return_value=httpx.Response(503))


def test_off_down_new_barcode_found_in_usda(session, client, off_mock, fdc, fdc_mock, settings):
    _off_down(off_mock, "0012345678905", "012345678905")
    fdc_mock(_usda_food())
    r = get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert r.status == "fetched" and r.product.source == "usda"
    assert r.product.ingredients_text == "USDA FLOUR, WATER"
    # Open Food Facts is asked again after a day, not after the usual 90
    assert r.product.fetched_at == NOW - timedelta(days=settings.refresh_days - 1)
    assert session.scalar(select(func.count()).select_from(WantedBarcode)) == 0


def test_off_back_up_replaces_the_usda_stopgap(session, client, off_mock, fdc, fdc_mock):
    _off_down(off_mock, "0012345678905", "012345678905")
    fdc_mock(_usda_food())
    get_product(session, client, "012345678905", NOW, fdc=fdc)
    off_mock("0012345678905", "off_bread.json")
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=2), fdc=fdc)
    assert r.status == "refreshed" and r.product.source == "off"
    assert r.product.ingredients_text.startswith("Whole wheat flour")


def test_off_down_and_usda_has_nothing_is_still_unavailable(session, client, off_mock, fdc, fdc_mock):
    _off_down(off_mock, "0012345678905", "012345678905")
    fdc_mock()
    with pytest.raises(OffUnavailable):
        get_product(session, client, "012345678905", NOW, fdc=fdc)
    assert session.scalars(select(WantedBarcode)).all() == []  # never "not found" while OFF is down
    assert session.scalars(select(Product)).all() == []


def test_off_down_stale_product_is_served_from_the_database(session, client, off_mock):
    route = off_mock("0012345678905", "off_bread.json")
    get_product(session, client, "0012345678905", NOW)
    route.mock(return_value=httpx.Response(503))
    later = NOW + timedelta(days=91)
    r = get_product(session, client, "0012345678905", later)
    assert r.status == "cached" and r.product.ingredients_text.startswith("Whole wheat flour")
    assert r.product.fetched_at == NOW  # not restamped: the next scan tries Open Food Facts again
    assert r.product.last_scanned_at == later
    route.mock(side_effect=None, return_value=httpx.Response(
        200, json=json.loads((FIXTURES / "off_bread.json").read_text())))
    assert get_product(session, client, "0012345678905", later + timedelta(days=1)).status == "refreshed"


def test_off_down_stale_product_keeps_its_off_data_over_usda(session, client, off_mock, fdc, fdc_mock):
    route = off_mock("0012345678905", "off_bread.json")
    get_product(session, client, "0012345678905", NOW, fdc=fdc)
    route.mock(return_value=httpx.Response(503))
    fdc_mock(_usda_food())
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=91), fdc=fdc)
    assert r.status == "cached" and r.product.source == "off"
    assert r.product.ingredients_text.startswith("Whole wheat flour")


def test_off_down_stale_product_without_ingredients_is_still_unavailable(session, client, off_mock):
    route = off_mock("0012345678905", "off_bread.json", ingredients_text="", ingredients_text_en="")
    get_product(session, client, "0012345678905", NOW)
    route.mock(return_value=httpx.Response(503))
    with pytest.raises(OffUnavailable):
        get_product(session, client, "0012345678905", NOW + timedelta(days=91))


def test_a_view_does_not_restamp_a_cached_product_but_a_first_fetch_is_stamped(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json")
    first = get_product(session, client, "0012345678905", NOW, scanned=False)
    assert first.status == "fetched" and first.product.last_scanned_at == NOW
    later = get_product(session, client, "0012345678905", NOW + timedelta(days=3), scanned=False)
    assert later.status == "cached" and later.product.last_scanned_at == NOW
    assert get_product(session, client, "0012345678905", NOW + timedelta(days=4)).product.last_scanned_at == NOW + timedelta(days=4)


def test_a_view_that_refreshes_stale_data_does_not_restamp(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json")
    get_product(session, client, "0012345678905", NOW)
    later = get_product(session, client, "0012345678905", NOW + timedelta(days=91), scanned=False)
    assert later.status == "refreshed" and later.product.last_scanned_at == NOW


# --- Source map Task 2: Open Food Facts origin and manufacturing places ---

from ingredientsbuddy.off import OFF_FIELDS, _parse  # noqa: E402


def test_parse_places_from_tags():
    p = _parse("0012345678905", {"origins_tags": ["en:italy"], "origins": "Italia"})
    assert p.origins == ["en:italy"] and p.manufacturing_places == []
    assert {"origins", "origins_tags", "manufacturing_places", "manufacturing_places_tags"} <= set(
        OFF_FIELDS.split(",")
    )


def test_parse_places_from_text():
    p = _parse("0012345678905", {"manufacturing_places": "Plano, Texas, USA", "manufacturing_places_tags": []})
    assert p.manufacturing_places == ["Plano", "Texas", "USA"]
    assert _parse("1", {"origins": " , Spain ,, "}).origins == ["Spain"]


def test_parse_places_caps():
    p = _parse("0012345678905", {"origins_tags": [c * 200 for c in "abcdefghijklmno"]})
    assert len(p.origins) == 10 and all(len(o) == 120 for o in p.origins)
    assert p.origins[0] == "a" * 120  # the first ten, in order


def test_parse_places_bad_types():
    p = _parse("0012345678905", {"origins_tags": "x", "origins": 5})
    assert p.origins == []
    p = _parse("0012345678905", {"origins_tags": ["en:italy", 3]})  # not a list of strings
    assert p.origins == []


def test_apply_stores_places(session, client, off_mock):
    off_mock(
        "0012345678905", "off_bread.json",
        origins_tags=["en:italy"], manufacturing_places="Plano, Texas",
    )
    get_product(session, client, "0012345678905", NOW)
    session.expire_all()
    p = session.get(Product, "0012345678905")
    assert p.origins == ["en:italy"] and p.manufacturing_places == ["Plano", "Texas"]


def test_places_change_keeps_result(session, client, off_mock):
    off_mock("0012345678905", "off_bread.json", origins_tags=["en:italy"])
    p = get_product(session, client, "0012345678905", NOW).product
    p.result, p.rules_version = {"score": 3}, "v1"
    session.commit()
    off_mock("0012345678905", "off_bread.json", origins_tags=["en:spain"])
    r = get_product(session, client, "0012345678905", NOW + timedelta(days=91))
    assert r.status == "refreshed" and r.product.origins == ["en:spain"]
    assert r.product.result is not None and r.product.rules_version == "v1"


def test_usda_only_product_has_no_places(session, client, off_mock, fdc, fdc_mock):
    off_mock("0012345678905", None)
    off_mock("012345678905", None)
    fdc_mock(_usda_food())
    p = get_product(session, client, "012345678905", NOW, fdc=fdc).product
    assert p.source == "usda"
    assert not p.origins and not p.manufacturing_places


def test_merge_keeps_off_places(session, client, off_mock, fdc, fdc_mock):
    off_mock(
        "0012345678905", "off_bread.json", ingredients_text_en="", ingredients_text="",
        origins_tags=["en:italy"],
    )
    fdc_mock(_usda_food())
    p = get_product(session, client, "0012345678905", NOW, fdc=fdc).product
    assert p.source == "off+usda" and p.origins == ["en:italy"]
