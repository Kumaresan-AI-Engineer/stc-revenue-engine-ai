"""Firecrawl (https://docs.firecrawl.dev): reads a page, JavaScript-rendered ones included, as Markdown. Only
the fallback for a page Tavily could not read (see composite.py)."""

import httpx

from revenue_engine_ai.web.ports import Page, SourceUnavailable
from revenue_engine_ai.web.urls import check_public_url

NAME = "firecrawl"


class FirecrawlClient:
    def __init__(
        self, api_key: str, http: httpx.AsyncClient, *, base_url: str, timeout_s: float, max_chars: int
    ) -> None:
        self._key = api_key
        self._http = http
        self._base = base_url.rstrip("/")
        self._timeout = timeout_s
        self._max_chars = max_chars

    async def scrape(self, url: str) -> Page:
        check_public_url(url)
        try:
            response = await self._http.post(
                f"{self._base}/scrape",
                json={
                    "url": url,
                    "formats": ["markdown"],
                    "onlyMainContent": True,
                    "timeout": int(self._timeout * 1000),
                },
                headers={"Authorization": f"Bearer {self._key}"},
                # A little longer than the scrape's own limit, so Firecrawl answers first.
                timeout=self._timeout + 5,
            )
        except httpx.TimeoutException as exc:
            raise SourceUnavailable(NAME, "timed out") from exc
        except httpx.HTTPError as exc:
            raise SourceUnavailable(NAME, "could not be reached") from exc
        if response.status_code >= 400:
            # Never fatal: the fallback is optional, so a bad key or limit only means there is no fallback.
            raise SourceUnavailable(NAME, f"answered with status {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise SourceUnavailable(NAME, "returned an unreadable answer") from exc
        content = (data.get("data") or {}) if isinstance(data, dict) else {}
        text = str(content.get("markdown") or "")
        return Page(url=url, text=text.strip()[: self._max_chars], provider=NAME)
