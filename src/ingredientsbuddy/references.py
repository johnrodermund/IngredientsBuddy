"""Reference link verification: no invented or off-list URL is ever stored."""

import time

import httpx

from ingredientsbuddy.llm import Reference

ALLOWED_DOMAINS = (
    "fda.gov",
    "ecfr.gov",
    "fao.org",
    "efsa.europa.eu",
    "openfoodfacts.org",
    "ncbi.nlm.nih.gov",
    "doi.org",
)
MAX_REFERENCES = 3
MAX_HOPS = 3
HOP_TIMEOUT_SECONDS = 5.0
DEADLINE_SECONDS = 8.0
USER_AGENT = "IngredientsBuddy/0.1 reference-check"


def _allowed(url: httpx.URL) -> bool:
    host = (url.host or "").lower()
    return url.scheme == "https" and any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _reachable(url: httpx.URL, http: httpx.Client) -> bool:
    """Follow at most MAX_HOPS redirects by hand; each target is checked before it is requested."""
    deadline = time.monotonic() + DEADLINE_SECONDS
    headers = {"User-Agent": USER_AGENT}
    for _ in range(MAX_HOPS + 1):
        if not _allowed(url):
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        timeout = min(HOP_TIMEOUT_SECONDS, remaining)
        resp = http.head(url, headers=headers, timeout=timeout, follow_redirects=False)
        if resp.status_code == 405:
            with http.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=False) as resp:
                pass  # headers only; the body is never read
        if 300 <= resp.status_code < 400 and "location" in resp.headers:
            url = url.join(resp.headers["location"])
            continue
        return resp.status_code < 400
    return False  # too many redirects


def verify_references(refs: list[Reference], http: httpx.Client) -> list[Reference]:
    """Keep up to 3 references that are https, on an allowed domain, and reachable (2xx/3xx)."""
    unique = list({r.url: r for r in refs}.values())  # dedupe by URL, first position
    kept: list[Reference] = []
    for ref in unique[:MAX_REFERENCES]:
        try:
            if _reachable(httpx.URL(ref.url), http):
                kept.append(ref)
        except (httpx.HTTPError, httpx.InvalidURL):
            continue
    return kept
