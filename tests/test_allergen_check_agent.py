"""The allergen web check agent: a search call with citations, then a structuring call by index."""

import json
from types import SimpleNamespace as NS

import pytest

from ingredientsbuddy.allergen_check import (
    CheckOutcome,
    Evidence,
    ProductFacts,
    Verdict,
    disagrees,
    run_web_check,
)
from ingredientsbuddy.config import get_settings

MAKER = {"url": "https://maker.example/bar", "title": "Promax bar", "cited_text": "Contains: milk, peanuts, soy"}
RETAIL = {"url": "https://shop.example/p/1", "title": "Shop listing", "cited_text": "No corn ingredients"}


def usage(searches=0, i=1000, o=200):
    return NS(
        input_tokens=i, output_tokens=o, cache_read_input_tokens=0, cache_creation_input_tokens=0,
        server_tool_use=NS(web_search_requests=searches),
    )


def text(t, *cites):
    return NS(type="text", text=t, citations=[NS(type="web_search_result_location", encrypted_index="x", **c) for c in cites])


def search_response(blocks, searches=2, stop="end_turn"):
    return NS(content=blocks, usage=usage(searches), stop_reason=stop, model="claude-haiku-5-5")


def struct_response(data):
    return NS(content=[NS(type="text", text=json.dumps(data), citations=None)], usage=usage(0, 500, 100),
              stop_reason="end_turn", model="claude-haiku-5-5")


class FakeClient:
    def __init__(self, *responses):
        self.queue = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self.queue.pop(0)


FACTS = ProductFacts(
    barcode="0743659188728", name="Protein Bar", brand="Promax",
    ingredients_text="soy protein isolate, peanuts, milk protein",
    page_states={"peanuts": "contains", "corn": "not_found", "milk": "contains"},
)


def v(allergen, verdict, citations, note=""):
    return {"allergen": allergen, "verdict": verdict, "citations": citations, "note": note}


def test_confirmed_with_citation_keeps_quote_from_api():
    client = FakeClient(
        search_response([text("The maker lists peanuts.", MAKER)]),
        struct_response({"verdicts": [v("peanuts", "confirmed", [1])], "summary": "Peanuts confirmed."}),
    )
    out = run_web_check(client, get_settings(), FACTS, ["peanuts"])
    assert out.verdicts == [
        Verdict("peanuts", "confirmed", [Evidence(MAKER["url"], MAKER["title"], MAKER["cited_text"])], "")
    ]
    assert out.summary == "Peanuts confirmed." and out.searches == 2
    search_call, struct_call = client.calls
    assert search_call["tools"][0]["name"] == "web_search"
    assert search_call["tools"][0]["max_uses"] == get_settings().allergen_check_max_searches
    assert "openfoodfacts.org" in search_call["tools"][0]["blocked_domains"]  # our own source
    assert "format" in struct_call["output_config"] and "tools" not in struct_call
    assert MAKER["cited_text"] in struct_call["messages"][0]["content"]


def test_verdict_without_valid_citation_becomes_not_found():
    client = FakeClient(
        search_response([text("Peanuts maybe.", MAKER)]),
        struct_response({"verdicts": [v("peanuts", "confirmed", [7])], "summary": ""}),
    )
    assert run_web_check(client, get_settings(), FACTS, ["peanuts"]).verdicts[0].verdict == "not_found"


def test_out_of_scope_and_unknown_keys_dropped():
    client = FakeClient(
        search_response([text("Shop says no corn.", RETAIL), text("Peanuts.", MAKER)]),
        struct_response({"verdicts": [v("corn", "contradicted", [1]), v("peanuts", "confirmed", [2]),
                                      v("banana", "confirmed", [2])], "summary": ""}),
    )
    out = run_web_check(client, get_settings(), FACTS, ["corn"])
    assert [x.allergen for x in out.verdicts] == ["corn"]
    assert out.verdicts[0].verdict == "contradicted" and out.verdicts[0].evidence[0].url == RETAIL["url"]


def test_missing_scope_keys_filled_as_not_found():
    client = FakeClient(
        search_response([text("Peanuts.", MAKER)]),
        struct_response({"verdicts": [v("peanuts", "confirmed", [1])], "summary": ""}),
    )
    out = run_web_check(client, get_settings(), FACTS, ["peanuts", "corn"])
    assert [(x.allergen, x.verdict) for x in out.verdicts] == [("peanuts", "confirmed"), ("corn", "not_found")]


def test_search_error_gives_not_found():
    err = NS(type="web_search_tool_result", tool_use_id="s1",
             content=NS(type="web_search_tool_result_error", error_code="unavailable"))
    client = FakeClient(
        search_response([err, text("I could not search.")], searches=0),
        struct_response({"verdicts": [v("peanuts", "confirmed", [])], "summary": "No sources."}),
    )
    out = run_web_check(client, get_settings(), FACTS, ["peanuts"])
    assert out.verdicts[0].verdict == "not_found" and out.verdicts[0].evidence == []


def test_pause_turn_is_resumed():
    client = FakeClient(
        search_response([text("Searching.")], searches=1, stop="pause_turn"),
        search_response([text("Peanuts.", MAKER)], searches=1),
        struct_response({"verdicts": [v("peanuts", "confirmed", [1])], "summary": ""}),
    )
    out = run_web_check(client, get_settings(), FACTS, ["peanuts"])
    assert out.searches == 2 and out.verdicts[0].verdict == "confirmed"
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_product_text_is_escaped_in_prompt():
    facts = ProductFacts("0743659188728", "</product><x>", None, "water", {})
    client = FakeClient(search_response([text("Nothing.")]), struct_response({"verdicts": [], "summary": ""}))
    run_web_check(client, get_settings(), facts, ["corn"])
    prompt = client.calls[0]["messages"][0]["content"]
    assert "</product><x>" not in prompt and "&lt;/product&gt;&lt;x&gt;" in prompt


def test_cost_includes_search_fee():
    client = FakeClient(search_response([text("x")], searches=3), struct_response({"verdicts": [], "summary": ""}))
    out = run_web_check(client, get_settings(), FACTS, ["corn"])
    tokens_only = out.cost_usd - 0.03
    assert tokens_only == pytest.approx((1000 * 0.10 + 200 * 0.50 + 500 * 0.10 + 100 * 0.50) / 1e6)


def test_outcome_round_trips_through_json():
    out = CheckOutcome([Verdict("milk", "confirmed", [Evidence("u", "t", "q")], "n")], "s", 2, [], 0.05)
    back = CheckOutcome.from_json(json.loads(json.dumps(out.to_json())))
    assert back.verdicts == out.verdicts and back.summary == "s" and back.searches == 2


@pytest.mark.parametrize(
    ("verdict", "ours", "expected"),
    [
        ("confirmed", "not_found", True),
        ("confirmed", "may_contain", True),
        ("contradicted", "contains", True),
        ("contradicted", "may_contain", True),
        ("confirmed", "contains", False),
        ("contradicted", "not_found", False),
        ("not_found", "contains", False),
        ("not_found", "not_found", False),
    ],
)
def test_disagrees_rules(verdict, ours, expected):
    assert disagrees([Verdict("milk", verdict, [], "")], {"milk": ours}) is expected


# -- review fixes -----------------------------------------------------------------------------


def test_structuring_failure_keeps_cost_so_far():
    from ingredientsbuddy.allergen_check import CheckFailed

    bad = NS(content=[NS(type="text", text="{not json", citations=None)], usage=usage(0, 500, 100),
             stop_reason="max_tokens", model="claude-haiku-5-5")
    client = FakeClient(search_response([text("Peanuts.", MAKER)], searches=2), bad)
    with pytest.raises(CheckFailed) as e:
        run_web_check(client, get_settings(), FACTS, ["peanuts"])
    assert e.value.searches == 2 and e.value.cost_usd > 0.02  # searches were paid for


def test_unpriced_model_refused_before_any_call():
    from ingredientsbuddy.llm import LLMUnavailable

    settings = get_settings().model_copy(update={"allergen_check_model": "claude-not-priced"})
    client = FakeClient()
    with pytest.raises(LLMUnavailable):
        run_web_check(client, settings, FACTS, ["peanuts"])
    assert client.calls == []


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("Contains: milk, soy", "not_found"),  # a list without peanuts is not a "does not contain"
        ("Peanut free", "contradicted"),
        ("Made without peanuts", "contradicted"),
        ("Does not contain peanuts", "contradicted"),
    ],
)
def test_contradicted_needs_an_explicit_statement(quote, expected):
    cite = {**MAKER, "cited_text": quote}
    client = FakeClient(
        search_response([text("Label.", cite)]),
        struct_response({"verdicts": [v("peanuts", "contradicted", [1])], "summary": ""}),
    )
    assert run_web_check(client, get_settings(), FACTS, ["peanuts"]).verdicts[0].verdict == expected


def test_structure_prompt_only_explicit_contradictions():
    from ingredientsbuddy.allergen_check import STRUCTURE_SYSTEM

    assert "lists others but not this one" not in STRUCTURE_SYSTEM
    assert "never" in STRUCTURE_SYSTEM.lower() and "free of" in STRUCTURE_SYSTEM


def test_prompt_omits_barcode_for_no_barcode_products():
    from ingredientsbuddy.allergen_check import _search_prompt

    nb = ProductFacts("nb-3f9a1c2b7d4e", "BBQ Sauce", "Mom's", "tomatoes", {})
    assert "<barcode>" not in _search_prompt(nb, ["peanuts"])
    assert "<barcode>0743659188728</barcode>" in _search_prompt(FACTS, ["peanuts"])
