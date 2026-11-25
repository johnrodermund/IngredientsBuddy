"""Reference link verification: no invented or off-list URL is ever stored."""

from urllib.parse import urlsplit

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
TIMEOUT_SECONDS = 5.0


def _allowed_host(host: str | None) -> bool:
    host = (host or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _is_allowed_https(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and _allowed_host(parts.hostname)


def verify_references(refs: list[Reference], http: httpx.Client) -> list[Reference]:
    """Keep references that are https, on an allowed domain, and answer a GET with 2xx/3xx."""
    kept: list[Reference] = []
    seen: set[str] = set()
    for ref in refs:
        if ref.url in seen:
            continue
        seen.add(ref.url)
        if not _is_allowed_https(ref.url):
            continue
        try:
            resp = http.get(ref.url, follow_redirects=True, timeout=TIMEOUT_SECONDS)
        except (httpx.HTTPError, httpx.InvalidURL):
            continue
        if resp.status_code < 400 and _is_allowed_https(str(resp.url)):
            kept.append(ref)
    return kept
