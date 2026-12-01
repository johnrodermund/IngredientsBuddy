import copy
import csv
import json
from pathlib import Path

import httpx
import pytest
import respx
import yaml

from ingredientsbuddy.config import get_settings
from ingredientsbuddy.fdc import FDC_SEARCH_URL, FdcClient, make_fdc_client

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parent.parent
BREAD = json.loads((FIXTURES / "fdc_search_bread.json").read_text())


@pytest.fixture
def settings():
    return get_settings().model_copy(update={"fdc_api_key": "test-key"})


@pytest.fixture
def client(settings):
    return FdcClient(settings)


@pytest.fixture
def fdc_mock():
    """FDC search is full-text: the mock answers every query with the whole fixture."""
    with respx.mock(assert_all_called=False) as router:
        route = router.get(FDC_SEARCH_URL)

        def answer(data):
            route.mock(return_value=httpx.Response(200, json=data))
            return route

        answer(BREAD)
        answer.route = route
        yield answer


def _with_food(**patch):
    data = copy.deepcopy(BREAD)
    data["foods"][0].update(patch)
    return data


def test_fetch_ignores_non_exact_gtin(fdc_mock, client):
    # none of the three foods has this GTIN, so nothing is accepted
    assert client.fetch("0012345678900") is None


def test_fetch_matches_with_leading_zeros(fdc_mock, client):
    p = client.fetch("0012345678905")
    assert p is not None and p.barcode == "0012345678905" and p.source == "usda"


def test_fetch_sends_key_and_branded_filter(fdc_mock, client):
    client.fetch("012345678905")
    params = fdc_mock.route.calls.last.request.url.params
    assert params["api_key"] == "test-key"
    assert params["dataType"] == "Branded"
    assert params["query"] == "012345678905"


def test_fetch_picks_latest_published(fdc_mock, client):
    assert client.fetch("012345678905").ingredients_text.startswith("WHOLE WHEAT FLOUR")


def test_name_and_brand(fdc_mock, client):
    p = client.fetch("012345678905")
    assert p.name == "100% Whole Wheat Bread"
    assert p.brand == "SUNNY LOAF"


def test_brand_falls_back_to_owner(fdc_mock, client):
    fdc_mock(_with_food(brandName=None))
    assert client.fetch("012345678905").brand == "Example Bakeries Inc."


def test_nutrients_converted_to_off_keys(fdc_mock, client):
    n = client.fetch("012345678905").nutriments
    assert n["sodium_100g"] == pytest.approx(0.4)
    assert n["fat_100g"] == 3.5
    assert n["energy-kcal_100g"] == 250
    assert n["added-sugars_100g"] == 4
    assert not any(k.startswith("calcium") for k in n)  # unmapped nutrients are dropped


def test_kj_energy_converted(fdc_mock, client):
    fdc_mock(
        _with_food(
            foodNutrients=[{"nutrientNumber": "208", "unitName": "kJ", "value": 1046}]
        )
    )
    assert client.fetch("012345678905").nutriments["energy-kcal_100g"] == pytest.approx(250, abs=0.1)


def test_unknown_unit_skipped(fdc_mock, client):
    fdc_mock(_with_food(foodNutrients=[{"nutrientNumber": "204", "unitName": "IU", "value": 9}]))
    assert "fat_100g" not in client.fetch("012345678905").nutriments


def test_category_mapped_and_serving(fdc_mock, client):
    p = client.fetch("012345678905")
    assert p.categories == ["en:cereals-and-potatoes", "en:breads"]
    assert p.serving_quantity == 28
    assert p.nova_group is None and p.product_type == "food" and p.image_url is None
    assert p.allergens == [] and p.traces == []


def test_unmapped_category_is_empty(fdc_mock, client):
    fdc_mock(_with_food(foodCategory="Something Nobody Mapped"))
    assert client.fetch("012345678905").categories == []


def test_serving_in_other_units_is_none(fdc_mock, client):
    fdc_mock(_with_food(servingSizeUnit="oz"))
    assert client.fetch("012345678905").serving_quantity is None


def test_blank_ingredients_become_none(fdc_mock, client):
    fdc_mock(_with_food(ingredients="  "))
    assert client.fetch("012345678905").ingredients_text is None


@pytest.mark.parametrize("failure", [429, 500, "timeout", "not json", "wrong shape"])
def test_fetch_failure_returns_none(failure, fdc_mock, client):
    route = fdc_mock.route
    if failure == "timeout":
        route.mock(side_effect=httpx.ReadTimeout("slow"))
    elif failure == "not json":
        route.mock(return_value=httpx.Response(200, text="<html>"))
    elif failure == "wrong shape":
        route.mock(return_value=httpx.Response(200, json=["foods"]))
    else:
        route.mock(return_value=httpx.Response(failure, json={}))
    assert client.fetch("012345678905") is None
    assert client.search("bread") == []


def test_failure_log_hides_api_key(fdc_mock, client, caplog):
    fdc_mock.route.mock(return_value=httpx.Response(500, json={}))
    client.fetch("012345678905")
    assert "test-key" not in caplog.text


def test_no_api_key_means_no_client():
    assert make_fdc_client(get_settings()) is None


def test_make_client_with_key(settings):
    assert isinstance(make_fdc_client(settings), FdcClient)


def test_search_returns_products(fdc_mock, client):
    found = client.search("whole wheat bread")
    assert [p.source for p in found] == ["usda"] * 3
    assert fdc_mock.route.calls.last.request.url.params["pageSize"] == "5"


def test_category_tags_exist_in_averages():
    mapping = yaml.safe_load(
        (ROOT / "src" / "ingredientsbuddy" / "fdc_categories.yaml").read_text(encoding="utf-8")
    )
    with open(ROOT / "data" / "category_averages.csv", encoding="utf-8") as f:
        known = {row["category_tag"] for row in csv.DictReader(f)}
    assert len(mapping) >= 40
    missing = {tag for tags in mapping.values() for tag in tags} - known
    assert not missing


def test_branded_food_category_still_read(fdc_mock, client):
    # the food-details endpoint names the field brandedFoodCategory; accept it too
    data = _with_food(brandedFoodCategory="Soda")
    del data["foods"][0]["foodCategory"]
    fdc_mock(data)
    assert client.fetch("012345678905").categories[-1] == "en:sodas"


def test_fetch_tries_padded_forms(fdc_mock, client):
    """FDC only finds a GTIN in the exact form it stored (full-text token)."""
    queries = []

    def answer(request):
        q = request.url.params["query"]
        queries.append(q)
        hit = q == "00012345678905"
        return httpx.Response(200, json=BREAD if hit else {"totalHits": 0, "foods": []})

    fdc_mock.route.mock(side_effect=answer)
    p = client.fetch("012345678905")
    assert p is not None and p.barcode == "012345678905"
    assert queries == ["012345678905", "0012345678905", "00012345678905"]


def test_fetch_stops_at_first_hit(fdc_mock, client):
    client.fetch("012345678905")
    assert fdc_mock.route.call_count == 1


def test_fetch_failure_stops_trying(fdc_mock, client):
    fdc_mock.route.mock(return_value=httpx.Response(429, json={}))
    assert client.fetch("012345678905") is None
    assert fdc_mock.route.call_count == 1  # a rate limit is not retried with other forms


def test_fetch_tries_shorter_form_for_13_digit_scan(fdc_mock, client):
    queries = []

    def answer(request):
        queries.append(request.url.params["query"])
        hit = request.url.params["query"] == "012345678905"
        return httpx.Response(200, json=BREAD if hit else {"totalHits": 0, "foods": []})

    fdc_mock.route.mock(side_effect=answer)
    assert client.fetch("0012345678905") is not None
    assert "012345678905" in queries


# --- final review fixes: deadline, miss cache, failure pause ---


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _client_with_clock(settings, clock, **update):
    return FdcClient(settings.model_copy(update=update), clock=clock)


def test_miss_is_cached(settings, fdc_mock):
    clock = Clock()
    client = _client_with_clock(settings, clock, fdc_miss_ttl_s=100)
    fdc_mock({"totalHits": 0, "foods": []})
    assert client.fetch("012345678905") is None
    assert client.fetch("0012345678905") is None  # same GTIN, other padding: cached
    assert fdc_mock.route.call_count == 3
    clock.t += 101
    client.fetch("012345678905")
    assert fdc_mock.route.call_count == 6


def test_failure_pauses_fdc(settings, fdc_mock):
    clock = Clock()
    client = _client_with_clock(settings, clock, fdc_failure_pause_s=60)
    fdc_mock.route.mock(return_value=httpx.Response(429, json={}))
    assert client.lookup("012345678905").failed
    assert client.lookup("099999999990").failed  # paused: no request
    assert client.search("bread") == []
    assert fdc_mock.route.call_count == 1
    clock.t += 61
    client.lookup("099999999990")
    assert fdc_mock.route.call_count == 2


def test_deadline_stops_slow_fdc(settings, fdc_mock):
    clock = Clock()
    client = _client_with_clock(settings, clock, fdc_timeout_s=5.0)

    def slow(request):
        clock.t += 3  # each answer takes 3 s of the 5 s budget
        return httpx.Response(200, json={"totalHits": 0, "foods": []})

    fdc_mock.route.mock(side_effect=slow)
    result = client.lookup("012345678905")
    assert result.product is None and result.failed  # out of time: unknown, not a miss
    assert fdc_mock.route.call_count == 2


def test_lookup_reports_found_and_miss(fdc_mock, client):
    found = client.lookup("012345678905")
    assert found.product is not None and not found.failed
    fdc_mock({"totalHits": 0, "foods": []})
    miss = client.lookup("099999999990")
    assert miss.product is None and not miss.failed
