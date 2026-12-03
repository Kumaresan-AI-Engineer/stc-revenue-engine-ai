"""Tavily first, Firecrawl only as a fallback, under strict conditions. One instance serves one research run:
it remembers which addresses this run's searches returned."""

import logging
from typing import Protocol

from revenue_engine_ai.web.ports import Page, SearchHit, SourceUnavailable
from revenue_engine_ai.web.urls import check_public_url, same_page

log = logging.getLogger(__name__)


class _Searcher(Protocol):
    async def search(self, query: str) -> list[SearchHit]: ...

    async def fetch(self, url: str) -> Page: ...


class _Scraper(Protocol):
    async def scrape(self, url: str) -> Page: ...


class WebResearchGateway:
    def __init__(self, tavily: _Searcher, firecrawl: _Scraper | None, *, min_page_chars: int) -> None:
        self._tavily = tavily
        self._firecrawl = firecrawl
        self._min = min_page_chars
        self._found: set[str] = set()

    async def search(self, query: str) -> list[SearchHit]:
        hits = await self._tavily.search(query)
        self._found.update(same_page(h.url) for h in hits)
        log.info("web_search", extra={"fields": {"provider": "tavily", "results": len(hits)}})
        return hits

    def _may_fall_back(self, url: str) -> bool:
        # Firecrawl is called only when a search returned something, only for one of those addresses, and only
        # when a key is set. Anything else carries on with Tavily alone, without an error.
        return self._firecrawl is not None and bool(self._found) and same_page(url) in self._found

    async def fetch(self, url: str) -> Page:
        check_public_url(url)
        page: Page | None = None
        failure: SourceUnavailable | None = None
        try:
            page = await self._tavily.fetch(url)
        except SourceUnavailable as exc:
            if exc.fatal:
                raise
            failure = exc
        if page is not None and len(page.text) >= self._min:
            log.info("web_fetch", extra={"fields": {"provider": page.provider, "chars": len(page.text)}})
            return page
        if self._firecrawl is not None and self._may_fall_back(url):
            try:
                fallback = await self._firecrawl.scrape(url)
            except SourceUnavailable as exc:
                log.info("web_fetch_fallback_failed", extra={"fields": {"reason": exc.reason}})
            else:
                if fallback.text:
                    log.info(
                        "web_fetch",
                        extra={"fields": {"provider": fallback.provider, "chars": len(fallback.text)}},
                    )
                    return fallback
        if page is not None and page.text:
            return page  # thin, but all there is
        if failure is not None:
            raise failure
        return page if page is not None else Page(url=url, text="", provider="tavily")
