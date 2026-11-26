"""Reference links: no invented or off-list URL is ever stored.

Research returns 21 CFR section numbers, never URLs; `cfr_references` builds the eCFR link in
code. `verify_references` keeps a link only when it answers. The one exception is a code-built
eCFR link when ecfr.gov refuses the checker itself (401/403/406/429): its format is validated, so
it is kept as "unverified-structural" and shown with the note "link not checked".
"""

import re
import time
from typing import Literal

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

# Title 21 has parts 1 to 1499; a section is "<part>.<number>".
_CFR_SECTION = re.compile(r"(?:21\s*C\.?\s*F\.?\s*R\.?\s*)?(?:§\s*)?(\d{1,4})\.(\d{1,5})", re.IGNORECASE)
_MAX_CFR_PART = 1499
ECFR_SECTION_URL = "https://www.ecfr.gov/current/title-21/section-{part}.{section}"
_ECFR_STRUCTURAL = re.compile(r"https://www\.ecfr\.gov/current/title-21/section-\d{1,4}\.\d{1,5}")
# Status codes that mean ecfr.gov refused the checker (bot blocking), not that the section is missing.
BLOCKED_STATUSES = frozenset({401, 403, 406, 429})

Check = Literal["verified", "unverified-structural"]


class CheckedReference(Reference):
    check: Check = "verified"


def is_code_built_ecfr(url: str) -> bool:
    """True for exactly the eCFR section link shape cfr_url builds."""
    return _ECFR_STRUCTURAL.fullmatch(url) is not None


def cfr_url(section: str) -> str | None:
    """The eCFR link for a 21 CFR section ("21 CFR 184.1033" or "184.1033"), or None if malformed."""
    m = _CFR_SECTION.fullmatch(section.strip())
    if m is None or not 1 <= int(m.group(1)) <= _MAX_CFR_PART:
        return None
    return ECFR_SECTION_URL.format(part=int(m.group(1)), section=m.group(2))


def cfr_references(sections: list[str]) -> list[CheckedReference]:
    """Code-built eCFR references for the well-formed sections (deduped, at most 3), not yet checked."""
    refs: dict[str, CheckedReference] = {}
    for raw in sections:
        url = cfr_url(raw)
        if url and url not in refs:
            number = url.rsplit("section-", 1)[1]
            refs[url] = CheckedReference(title=f"21 CFR {number}", url=url, check="unverified-structural")
    return list(refs.values())[:MAX_REFERENCES]


def _allowed(url: httpx.URL) -> bool:
    host = (url.host or "").lower()
    return url.scheme == "https" and any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _status(url: httpx.URL, http: httpx.Client) -> int | None:
    """Final status after at most MAX_HOPS redirects followed by hand (each target is checked before
    it is requested), or None for an off-list hop, too many redirects or a spent deadline."""
    deadline = time.monotonic() + DEADLINE_SECONDS
    headers = {"User-Agent": USER_AGENT}
    for _ in range(MAX_HOPS + 1):
        if not _allowed(url):
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        timeout = min(HOP_TIMEOUT_SECONDS, remaining)
        resp = http.head(url, headers=headers, timeout=timeout, follow_redirects=False)
        if resp.status_code == 405:
            with http.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=False) as resp:
                pass  # headers only; the body is never read
        if 300 <= resp.status_code < 400 and "location" in resp.headers:
            url = url.join(resp.headers["location"])
            continue
        return resp.status_code
    return None  # too many redirects


def verify_references(refs: list[Reference], http: httpx.Client) -> list[CheckedReference]:
    """Keep up to 3 references that are https, on an allowed domain, and reachable (2xx/3xx).

    A code-built eCFR section link that ecfr.gov refuses to show the checker is kept as
    "unverified-structural"; every other URL that does not answer is dropped.
    """
    unique = list({r.url: r for r in refs}.values())  # dedupe by URL, first position
    kept: list[CheckedReference] = []
    for ref in unique[:MAX_REFERENCES]:
        try:
            status = _status(httpx.URL(ref.url), http)
        except (httpx.HTTPError, httpx.InvalidURL):
            continue
        if status is None:
            continue
        if status < 400:
            kept.append(CheckedReference(title=ref.title, url=ref.url, check="verified"))
        elif status in BLOCKED_STATUSES and is_code_built_ecfr(ref.url):
            kept.append(CheckedReference(title=ref.title, url=ref.url, check="unverified-structural"))
    return kept
