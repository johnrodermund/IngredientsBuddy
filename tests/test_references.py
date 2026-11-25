import httpx
import pytest
import respx

from ingredientsbuddy.llm import Reference
from ingredientsbuddy.references import verify_references


@pytest.fixture
def respx_mock():
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        yield router


def _ref(url):
    return Reference(title="t", url=url)


def test_references_drop_unlisted_and_dead(respx_mock):
    respx_mock.head("https://www.fda.gov/ok").respond(200)
    respx_mock.head("https://www.fda.gov/gone").respond(404)
    with httpx.Client() as http:
        out = verify_references(
            [
                _ref("https://www.fda.gov/ok"),
                _ref("https://www.fda.gov/gone"),
                _ref("https://example.com/x"),
            ],
            http,
        )
    assert [r.url for r in out] == ["https://www.fda.gov/ok"]
    assert not any(c.request.url.host == "example.com" for c in respx_mock.calls)


def test_non_https_and_lookalike_domains_dropped(respx_mock):
    with httpx.Client() as http:
        out = verify_references(
            [
                _ref("http://www.fda.gov/a"),
                _ref("https://evilfda.gov/a"),
                _ref("https://fda.gov.evil.com/a"),
            ],
            http,
        )
    assert out == []
    assert respx_mock.calls.call_count == 0


def test_bare_domain_passes_and_duplicates_collapse(respx_mock):
    respx_mock.head("https://fda.gov/a").respond(200)
    with httpx.Client() as http:
        out = verify_references([_ref("https://fda.gov/a"), _ref("https://fda.gov/a")], http)
    assert len(out) == 1


def test_redirect_to_unlisted_domain_dropped(respx_mock):
    respx_mock.head("https://doi.org/10.1/x").respond(302, headers={"location": "https://evil.example/p"})
    respx_mock.head("https://evil.example/p").respond(200)
    respx_mock.head("https://doi.org/10.2/y").respond(302, headers={"location": "https://www.fda.gov/p"})
    respx_mock.head("https://www.fda.gov/p").respond(200)
    with httpx.Client() as http:
        out = verify_references([_ref("https://doi.org/10.1/x"), _ref("https://doi.org/10.2/y")], http)
    assert [r.url for r in out] == ["https://doi.org/10.2/y"]


def test_off_list_redirect_hop_is_never_requested(respx_mock):
    respx_mock.head("https://doi.org/a").respond(302, headers={"location": "http://169.254.169.254/x"})
    evil = respx_mock.head("http://169.254.169.254/x").respond(200)
    with httpx.Client() as http:
        assert verify_references([_ref("https://doi.org/a")], http) == []
    assert evil.call_count == 0


def test_redirect_hop_cap(respx_mock):
    for i in range(6):
        respx_mock.head(f"https://www.fda.gov/{i}").respond(
            302, headers={"location": f"https://www.fda.gov/{i + 1}"}
        )
    with httpx.Client() as http:
        assert verify_references([_ref("https://www.fda.gov/0")], http) == []
    assert respx_mock.calls.call_count == 4  # original + 3 hops


def test_head_405_falls_back_to_get(respx_mock):
    respx_mock.head("https://www.fda.gov/h").respond(405)
    get = respx_mock.get("https://www.fda.gov/h").respond(200)
    with httpx.Client() as http:
        assert len(verify_references([_ref("https://www.fda.gov/h")], http)) == 1
    assert get.call_count == 1


def test_only_first_three_references_are_checked_and_user_agent_sent(respx_mock):
    routes = [respx_mock.head(f"https://www.fda.gov/{i}").respond(200) for i in range(5)]
    with httpx.Client() as http:
        out = verify_references([_ref(f"https://www.fda.gov/{i}") for i in range(5)], http)
    assert len(out) == 3
    assert routes[3].call_count == 0
    assert routes[0].calls[0].request.headers["user-agent"].startswith("IngredientsBuddy/")


def test_network_error_drops_reference(respx_mock):
    respx_mock.head("https://www.fda.gov/t").mock(side_effect=httpx.ConnectTimeout("slow"))
    with httpx.Client() as http:
        assert verify_references([_ref("https://www.fda.gov/t")], http) == []
