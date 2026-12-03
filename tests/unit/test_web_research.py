"""The research sources against mocked Tavily and Firecrawl: what is asked of whom, when the fallback runs and
when it must not, the caps, and which addresses are refused."""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from revenue_engine_ai.core.config import Settings
from revenue_engine_ai.core.errors import RuleViolation
from revenue_engine_ai.web.composite import WebResearchGateway
from revenue_engine_ai.web.firecrawl import FirecrawlClient
from revenue_engine_ai.web.ports import SourceUnavailable
from revenue_engine_ai.web.providers import NOT_CONFIGURED, build_web_research
from revenue_engine_ai.web.tavily import TavilyClient
from revenue_engine_ai.web.urls import UnsafeUrl, check_public_url, domain_of, same_page

ABOUT = "https://acme.com/about"
LONG = "Acme builds cold-chain software. " * 20  # well over the 50-character minimum used below


@pytest.mark.parametrize(
    "url",
    [
        "ftp://acme.com/file",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://localhost/admin",
        "http://app.localhost/",
        "http://127.0.0.1/",
        "http://127.1/",
        "http://0x7f.1/",
        "http://2130706433/",
        "http://10.0.0.5/x",
        "http://172.16.4.4/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fe80::1]/",
        "http://intranet/",
        "http://billing.internal/",
        "http://printer.local/",
        "http://user:secret@acme.com/",
        "https:///nohost",
        "",
    ],
)
def test_private_and_odd_addresses_are_refused(url: str) -> None:
    with pytest.raises(UnsafeUrl):
        check_public_url(url)


@pytest.mark.parametrize("url", ["https://www.acme.com/about", "http://acme.co.uk", "https://8.8.8.8/"])
def test_public_addresses_pass(url: str) -> None:
    assert check_public_url(url) == url


def test_the_domain_is_read_from_a_website_as_typed() -> None:
    assert domain_of("www.Acme.com/about") == "acme.com"
    assert domain_of("https://acme.com") == "acme.com"
    with pytest.raises(UnsafeUrl):
        domain_of("localhost")
    with pytest.raises(UnsafeUrl):
        domain_of("http://10.0.0.1")


def test_two_spellings_of_one_page_match() -> None:
    assert same_page("HTTPS://Acme.com/about/#team") == same_page("https://acme.com/about")


@dataclass
class Vendors:
    """Tavily and Firecrawl as one mock transport; `calls` is every request made, as host + path."""

    hits: list[dict[str, Any]] = field(
        default_factory=lambda: [{"title": "About", "url": ABOUT, "content": "Acme", "score": 0.9}]
    )
    extract_text: str = LONG
    scrape_text: str = "# Acme\n" + LONG
    extract_status: int = 200
    search_status: int = 200
    scrape_status: int = 200
    calls: list[str] = field(default_factory=list)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    auth: list[str] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(f"{request.url.host}{request.url.path}")
        self.bodies.append(json.loads(request.content))
        self.auth.append(request.headers.get("authorization", ""))
        match request.url.path:
            case "/search":
                return httpx.Response(self.search_status, json={"results": self.hits})
            case "/extract":
                results = [{"url": ABOUT, "raw_content": self.extract_text}] if self.extract_text else []
                return httpx.Response(self.extract_status, json={"results": results, "failed_results": []})
            case "/v2/scrape":
                return httpx.Response(
                    self.scrape_status, json={"success": True, "data": {"markdown": self.scrape_text}}
                )
        return httpx.Response(404)


def _gateway(v: Vendors, *, firecrawl: bool = True, max_chars: int = 8000) -> WebResearchGateway:
    http = httpx.AsyncClient(transport=httpx.MockTransport(v.handle))
    tavily = TavilyClient("tvly-key", http, base_url="https://tavily.test", timeout_s=5, max_chars=max_chars)
    scraper = (
        FirecrawlClient(
            "fc-key", http, base_url="https://firecrawl.test/v2", timeout_s=5, max_chars=max_chars
        )
        if firecrawl
        else None
    )
    return WebResearchGateway(tavily, scraper, min_page_chars=50)


async def test_search_returns_title_url_snippet_and_score_with_the_key_as_a_bearer_token() -> None:
    v = Vendors()
    hits = await _gateway(v).search("Acme cold chain")
    assert [(h.title, h.url, h.snippet, h.score) for h in hits] == [("About", ABOUT, "Acme", 0.9)]
    assert v.calls == ["tavily.test/search"]
    assert v.bodies[0]["query"] == "Acme cold chain"
    assert v.auth == ["Bearer tvly-key"]


async def test_a_search_result_at_a_private_address_is_never_offered() -> None:
    v = Vendors(
        hits=[
            {"title": "Admin", "url": "http://169.254.169.254/x", "content": "", "score": 0.9},
            {"title": "About", "url": ABOUT, "content": "", "score": 0.5},
        ]
    )
    assert [h.url for h in await _gateway(v).search("Acme")] == [ABOUT]


async def test_a_page_Tavily_reads_in_full_is_used_without_Firecrawl() -> None:
    v = Vendors()
    gateway = _gateway(v)
    await gateway.search("Acme")
    page = await gateway.fetch(ABOUT)
    assert page.provider == "tavily" and page.text.startswith("Acme builds")
    assert "firecrawl.test/v2/scrape" not in v.calls


async def test_without_search_results_there_is_no_Firecrawl_call_at_all() -> None:
    v = Vendors(hits=[], extract_text="too short")
    gateway = _gateway(v)
    assert await gateway.search("Acme") == []
    page = await gateway.fetch(ABOUT)  # the thin page is returned as it is, with no error
    assert page.text == "too short" and page.provider == "tavily"
    assert not any(call.startswith("firecrawl") for call in v.calls)


async def test_a_thin_Tavily_page_is_read_by_Firecrawl_instead() -> None:
    v = Vendors(extract_text="Loading…")
    gateway = _gateway(v)
    await gateway.search("Acme")
    page = await gateway.fetch(ABOUT)
    assert page.provider == "firecrawl" and page.text.startswith("# Acme")
    assert v.calls == ["tavily.test/search", "tavily.test/extract", "firecrawl.test/v2/scrape"]
    scrape = v.bodies[-1]
    assert scrape["url"] == ABOUT and scrape["formats"] == ["markdown"]


async def test_a_page_Tavily_cannot_read_at_all_is_read_by_Firecrawl_instead() -> None:
    for v in (Vendors(extract_text=""), Vendors(extract_status=500)):
        gateway = _gateway(v)
        await gateway.search("Acme")
        assert (await gateway.fetch(ABOUT)).provider == "firecrawl"


async def test_Firecrawl_only_reads_addresses_that_a_search_returned() -> None:
    v = Vendors(extract_text="Loading…")
    gateway = _gateway(v)
    await gateway.search("Acme")
    page = await gateway.fetch("https://acme.com/careers")  # not in the results
    assert page.provider == "tavily"
    assert not any(call.startswith("firecrawl") for call in v.calls)


async def test_a_spelling_variant_of_a_result_still_counts_as_that_result() -> None:
    v = Vendors(extract_text="Loading…")
    gateway = _gateway(v)
    await gateway.search("Acme")
    assert (await gateway.fetch("https://ACME.com/about/")).provider == "firecrawl"


async def test_without_a_Firecrawl_key_a_thin_page_is_returned_by_Tavily_alone_without_an_error() -> None:
    v = Vendors(extract_text="Loading…")
    gateway = _gateway(v, firecrawl=False)
    await gateway.search("Acme")
    page = await gateway.fetch(ABOUT)
    assert page.provider == "tavily" and page.text == "Loading…"
    assert not any(call.startswith("firecrawl") for call in v.calls)


async def test_when_Firecrawl_fails_too_the_thin_Tavily_page_is_what_there_is() -> None:
    v = Vendors(extract_text="Loading…", scrape_status=500)
    gateway = _gateway(v)
    await gateway.search("Acme")
    assert (await gateway.fetch(ABOUT)).text == "Loading…"


async def test_when_nothing_could_be_read_the_failure_is_reported() -> None:
    v = Vendors(extract_status=500, scrape_status=500)
    gateway = _gateway(v)
    await gateway.search("Acme")
    with pytest.raises(SourceUnavailable) as caught:
        await gateway.fetch(ABOUT)
    assert not caught.value.fatal


async def test_a_page_is_cut_at_the_character_cap() -> None:
    v = Vendors(extract_text="x" * 5000)
    gateway = _gateway(v, max_chars=200)
    await gateway.search("Acme")
    assert len((await gateway.fetch(ABOUT)).text) == 200


async def test_a_rejected_Tavily_key_stops_the_run_but_a_rate_limit_does_not() -> None:
    with pytest.raises(SourceUnavailable) as bad_key:
        await _gateway(Vendors(search_status=401)).search("Acme")
    assert bad_key.value.fatal
    with pytest.raises(SourceUnavailable) as limited:
        await _gateway(Vendors(search_status=429)).search("Acme")
    assert not limited.value.fatal


async def test_a_timeout_is_a_source_that_is_unavailable_not_a_crash() -> None:
    def slow(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    http = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    tavily = TavilyClient("k", http, base_url="https://tavily.test", timeout_s=1, max_chars=100)
    with pytest.raises(SourceUnavailable) as caught:
        await tavily.search("Acme")
    assert "timed out" in caught.value.reason


async def test_a_private_address_is_refused_before_any_request_leaves() -> None:
    v = Vendors()
    gateway = _gateway(v)
    await gateway.search("Acme")
    v.calls.clear()
    for url in ("http://localhost/", "http://10.1.1.1/x", "ftp://acme.com/f"):
        with pytest.raises(UnsafeUrl):
            await gateway.fetch(url)
    assert v.calls == []


def test_a_missing_Tavily_key_is_a_clear_error_and_never_a_silent_fallback() -> None:
    with pytest.raises(RuleViolation) as caught:
        build_web_research(Settings(_env_file=None, tavily_api_key=""))  # type: ignore[arg-type]
    assert caught.value.extra["rule"] == NOT_CONFIGURED
    assert "TAVILY_API_KEY" in caught.value.detail


def test_the_sources_are_built_with_only_the_Tavily_key() -> None:
    assert build_web_research(Settings(_env_file=None, tavily_api_key="tvly-key")) is not None  # type: ignore[arg-type]
