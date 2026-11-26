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


# --- Task 18: code-built eCFR references ---------------------------------------------------

from ingredientsbuddy.references import cfr_references, cfr_url  # noqa: E402

ECFR = "https://www.ecfr.gov/current/title-21/section-{}"


@pytest.mark.parametrize(
    "raw,want",
    [
        ("21 CFR 184.1033", "184.1033"),
        ("184.1033", "184.1033"),
        ("21 C.F.R. 172.480", "172.480"),
        ("21 CFR §101.22", "101.22"),
        ("  136.110 ", "136.110"),
    ],
)
def test_cfr_url_builds_the_ecfr_section_link(raw, want):
    assert cfr_url(raw) == ECFR.format(want)


@pytest.mark.parametrize(
    "raw",
    ["", "184", "21 CFR 184", "40 CFR 180.1", "abc.def", "184.1033/../x", "https://evil.example/184.1",
     "1840.1", "184.12345678"],
)
def test_malformed_or_other_title_sections_give_no_url(raw):
    assert cfr_url(raw) is None


def test_cfr_references_dedupe_cap_and_start_unchecked():
    refs = cfr_references(["184.1", "21 CFR 184.1", "bad", "172.2", "101.3", "101.4"])
    assert [r.url for r in refs] == [ECFR.format(s) for s in ("184.1", "172.2", "101.3")]
    assert refs[0].title == "21 CFR 184.1"
    assert all(r.check == "unverified-structural" for r in refs)


def test_live_ecfr_section_is_verified(respx_mock):
    respx_mock.head(ECFR.format("184.1")).respond(200)
    with httpx.Client() as http:
        (ref,) = verify_references(cfr_references(["184.1"]), http)
    assert ref.check == "verified"


@pytest.mark.parametrize("status", [401, 403, 406, 429])
def test_ecfr_blocking_the_checker_keeps_the_structural_link_as_unchecked(respx_mock, status):
    respx_mock.head(ECFR.format("184.1")).respond(status)
    with httpx.Client() as http:
        (ref,) = verify_references(cfr_references(["184.1"]), http)
    assert ref.url == ECFR.format("184.1") and ref.check == "unverified-structural"


def test_missing_ecfr_section_is_dropped(respx_mock):
    respx_mock.head(ECFR.format("999.9")).respond(404)
    with httpx.Client() as http:
        assert verify_references(cfr_references(["999.9"]), http) == []


def test_a_blocked_non_structural_ecfr_url_is_still_dropped(respx_mock):
    # Only the exact code-built shape earns the "link not checked" exception: never a model-written URL.
    url = "https://www.ecfr.gov/current/title-21/chapter-I/subchapter-B/part-137/section-137.200"
    respx_mock.head(url).respond(403)
    blocked_other = "https://www.fda.gov/x"
    respx_mock.head(blocked_other).respond(403)
    with httpx.Client() as http:
        assert verify_references([_ref(url), _ref(blocked_other)], http) == []
