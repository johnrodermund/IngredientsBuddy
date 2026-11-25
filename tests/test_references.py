import httpx

from ingredientsbuddy.llm import Reference
from ingredientsbuddy.references import verify_references


def _ref(url):
    return Reference(title="t", url=url)


def test_references_drop_unlisted_and_dead(respx_mock):
    respx_mock.get("https://www.fda.gov/ok").respond(200)
    respx_mock.get("https://www.fda.gov/gone").respond(404)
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
    respx_mock.get("https://fda.gov/a").respond(200)
    with httpx.Client() as http:
        out = verify_references([_ref("https://fda.gov/a"), _ref("https://fda.gov/a")], http)
    assert len(out) == 1


def test_redirect_to_unlisted_domain_dropped(respx_mock):
    respx_mock.get("https://doi.org/10.1/x").respond(302, headers={"location": "https://evil.example/p"})
    respx_mock.get("https://evil.example/p").respond(200)
    respx_mock.get("https://doi.org/10.2/y").respond(302, headers={"location": "https://www.fda.gov/p"})
    respx_mock.get("https://www.fda.gov/p").respond(200)
    with httpx.Client() as http:
        out = verify_references([_ref("https://doi.org/10.1/x"), _ref("https://doi.org/10.2/y")], http)
    assert [r.url for r in out] == ["https://doi.org/10.2/y"]


def test_network_error_drops_reference(respx_mock):
    respx_mock.get("https://www.fda.gov/t").mock(side_effect=httpx.ConnectTimeout("slow"))
    with httpx.Client() as http:
        assert verify_references([_ref("https://www.fda.gov/t")], http) == []
