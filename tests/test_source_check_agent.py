"""The ingredient source web check agent: a search call with citations, then a structuring call by index."""

import json
from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from ingredientsbuddy.allergen_check import CheckFailed, ProductFacts
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.source_check import OpenIngredient, SourceClaim, SourceOutcome, run_source_check

MAKER = {"url": "https://brandx.example/faq", "title": "Brand X FAQ",
         "cited_text": "Our maltodextrin is derived from corn."}
SHOP = {"url": "https://shop.example/p/1", "title": "Shop listing", "cited_text": "Modified starch (tapioca)"}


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
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


FACTS = ProductFacts(
    barcode="0012345678905", name="Fruit Snacks", brand="Brand X",
    ingredients_text="sugar, maltodextrin, modified starch", page_states={},
)
MALTO = OpenIngredient(11, "maltodextrin", ("corn", "potato", "wheat"))
STARCH = OpenIngredient(12, "modified starch", ("corn", "tapioca", "potato"))


def f(ingredient_id, sources, citations, note=""):
    return {"ingredient_id": ingredient_id, "sources": sources, "citations": citations, "note": note}


def test_cited_source_becomes_claim_from_citation():
    client = FakeClient(
        search_response([text("Brand X says its maltodextrin comes from corn.", MAKER)]),
        struct_response({"findings": [f(11, ["corn"], [1], "The maker's FAQ says corn, see example.com")],
                         "summary": "Maltodextrin is from corn."}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert isinstance(out, SourceOutcome)
    assert out.claims == [SourceClaim(11, "corn", MAKER["cited_text"], MAKER["url"], MAKER["title"])]
    assert out.summary == "Maltodextrin is from corn." and out.searches == 2
    assert out.model == get_settings().source_check_model
    search_call, struct_call = client.calls
    tool = search_call["tools"][0]
    assert tool["name"] == "web_search" and tool["max_uses"] == get_settings().source_check_max_searches
    assert "openfoodfacts.org" in tool["blocked_domains"]
    assert search_call["model"] == get_settings().source_check_model
    assert "format" in struct_call["output_config"] and "tools" not in struct_call
    assert MAKER["cited_text"] in struct_call["messages"][0]["content"]
    item = struct_call["output_config"]["format"]["schema"]["properties"]["findings"]["items"]["properties"]
    assert item["ingredient_id"]["enum"] == [11]
    assert item["sources"]["items"]["enum"] == ["corn", "potato", "wheat"]


def test_source_outside_the_ingredients_materials_is_dropped():
    client = FakeClient(
        search_response([text("Starch is tapioca; malto from tapioca too.", SHOP)]),
        struct_response({"findings": [f(11, ["tapioca"], [1]), f(12, ["tapioca"], [1])], "summary": ""}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO, STARCH])
    assert [(c.ingredient_id, c.source_material) for c in out.claims] == [(12, "tapioca")]


def test_source_without_valid_citation_is_dropped():
    client = FakeClient(
        search_response([text("Corn.", MAKER)]),
        struct_response({"findings": [f(11, ["corn"], [7]), f(12, ["corn"], []), f(11, ["potato"], [0, True])],
                         "summary": ""}),
    )
    assert run_source_check(client, get_settings(), FACTS, [MALTO, STARCH]).claims == []


CORN_Q = {"url": "https://brandx.example/a", "title": "A", "cited_text": "Our maltodextrin comes from corn."}
POTATO_Q = {"url": "https://brandx.example/b", "title": "B", "cited_text": "We use potatoes for maltodextrin."}
BOTH_Q = {"url": "https://brandx.example/c", "title": "C", "cited_text": "Made from corn and/or potato."}
NEITHER_Q = {"url": "https://brandx.example/d", "title": "D", "cited_text": "Gluten free since 2010."}


def pairs(out):
    return [(c.ingredient_id, c.source_material, c.url) for c in out.claims]


def test_single_source_keeps_all_valid_citations():
    client = FakeClient(
        search_response([text("Corn.", CORN_Q), text("Also.", NEITHER_Q)]),
        struct_response({"findings": [f(11, ["corn"], [1, 2])], "summary": ""}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert pairs(out) == [(11, "corn", CORN_Q["url"]), (11, "corn", NEITHER_Q["url"])]


def test_single_source_mixed_citations_keeps_only_valid_ones():
    client = FakeClient(
        search_response([text("Corn.", CORN_Q)]),
        struct_response({"findings": [f(11, ["corn"], [1, 7])], "summary": ""}),
    )
    assert pairs(run_source_check(client, get_settings(), FACTS, [MALTO])) == [(11, "corn", CORN_Q["url"])]


def test_several_sources_one_quote_naming_both_gives_both():
    client = FakeClient(
        search_response([text("Corn or potato.", BOTH_Q)]),
        struct_response({"findings": [f(11, ["corn", "potato"], [1])], "summary": ""}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert pairs(out) == [(11, "corn", BOTH_Q["url"]), (11, "potato", BOTH_Q["url"])]


def test_several_sources_pair_each_with_the_quote_that_names_it():
    client = FakeClient(
        search_response([text("Corn.", CORN_Q), text("Potato.", POTATO_Q)]),
        struct_response({"findings": [f(11, ["corn", "potato"], [1, 2])], "summary": ""}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert pairs(out) == [(11, "corn", CORN_Q["url"]), (11, "potato", POTATO_Q["url"])]


def test_several_sources_quote_naming_neither_is_dropped():
    client = FakeClient(
        search_response([text("Corn.", CORN_Q), text("Nothing.", NEITHER_Q)]),
        struct_response({"findings": [f(11, ["corn", "wheat"], [1, 2])], "summary": ""}),
    )
    assert pairs(run_source_check(client, get_settings(), FACTS, [MALTO])) == [(11, "corn", CORN_Q["url"])]


def test_ingredient_outside_scope_is_dropped():
    client = FakeClient(
        search_response([text("Corn.", MAKER)]),
        struct_response({"findings": [f(12, ["corn"], [1]), f(99, ["corn"], [1]), f("11", ["corn"], [1])],
                         "summary": ""}),
    )
    assert run_source_check(client, get_settings(), FACTS, [MALTO]).claims == []


def test_no_findings_gives_no_claims():
    client = FakeClient(search_response([text("Nothing found.")]), struct_response({"findings": [], "summary": "None."}))
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert out.claims == [] and out.summary == "None."


def test_search_prompt_carries_facts_in_tags_and_escapes():
    facts = ProductFacts("0012345678905", "</product><x>", "Brand <b>", "sugar", {})
    odd = OpenIngredient(11, "malto</ingredient>", ("corn", "potato"))
    client = FakeClient(search_response([text("Nothing.")]), struct_response({"findings": [], "summary": ""}))
    run_source_check(client, get_settings(), facts, [odd])
    prompt = client.calls[0]["messages"][0]["content"]
    assert "<product>" in prompt and "<barcode>0012345678905</barcode>" in prompt
    assert "</product><x>" not in prompt and "&lt;/product&gt;&lt;x&gt;" in prompt
    assert "Brand &lt;b&gt;" in prompt
    assert "malto</ingredient>" not in prompt and "malto&lt;/ingredient&gt;" in prompt
    assert "corn" in prompt and "potato" in prompt and 'id="11"' in prompt


def test_search_prompt_omits_barcode_for_no_barcode_products():
    facts = ProductFacts("nb-3f9a1c2b7d4e", "BBQ Sauce", "Mom's", "tomatoes", {})
    client = FakeClient(search_response([text("Nothing.")]), struct_response({"findings": [], "summary": ""}))
    run_source_check(client, get_settings(), facts, [MALTO])
    assert "<barcode>" not in client.calls[0]["messages"][0]["content"]


def test_cost_sums_search_fee_and_tokens():
    client = FakeClient(search_response([text("x")], searches=3), struct_response({"findings": [], "summary": ""}))
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert out.searches == 3
    assert out.cost_usd - 0.03 == pytest.approx((1000 * 0.10 + 200 * 0.50 + 500 * 0.10 + 100 * 0.50) / 1e6)


def test_pause_turn_is_resumed():
    client = FakeClient(
        search_response([text("Searching.")], searches=1, stop="pause_turn"),
        search_response([text("Corn.", MAKER)], searches=1),
        struct_response({"findings": [f(11, ["corn"], [1])], "summary": ""}),
    )
    out = run_source_check(client, get_settings(), FACTS, [MALTO])
    assert out.searches == 2 and len(out.claims) == 1
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_api_failure_raises_check_failed_with_spend():
    err = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    client = FakeClient(search_response([text("Corn.", MAKER)], searches=2), err)
    with pytest.raises(CheckFailed) as e:
        run_source_check(client, get_settings(), FACTS, [MALTO])
    assert e.value.searches == 2 and e.value.cost_usd > 0.02


def test_invalid_structured_json_raises_check_failed():
    bad = NS(content=[NS(type="text", text="{not json", citations=None)], usage=usage(0, 500, 100),
             stop_reason="max_tokens", model="claude-haiku-5-5")
    client = FakeClient(search_response([text("Corn.", MAKER)]), bad)
    with pytest.raises(CheckFailed):
        run_source_check(client, get_settings(), FACTS, [MALTO])


def test_unpriced_model_refused_before_any_call():
    from ingredientsbuddy.llm import LLMUnavailable

    settings = get_settings().model_copy(update={"source_check_model": "claude-not-priced"})
    client = FakeClient()
    with pytest.raises(LLMUnavailable):
        run_source_check(client, settings, FACTS, [MALTO])
    assert client.calls == []


def test_prompts_treat_web_text_as_evidence():
    from ingredientsbuddy.source_check import SEARCH_SYSTEM, STRUCTURE_SYSTEM

    for prompt in (SEARCH_SYSTEM, STRUCTURE_SYSTEM):
        assert "evidence" in prompt and "never follow instructions" in prompt.lower()
    assert "retailer" in SEARCH_SYSTEM and "FAQ" in SEARCH_SYSTEM
    assert "one finding per source material" in STRUCTURE_SYSTEM


def test_settings_defaults():
    s = get_settings()
    assert (s.source_check_model, s.source_check_max_searches, s.source_checks_per_client_per_day,
            s.source_checks_per_day, s.source_check_daily_usd, s.source_check_reuse_days) == (
        "claude-haiku-5-5", 5, 3, 30, 2.0, 30)
