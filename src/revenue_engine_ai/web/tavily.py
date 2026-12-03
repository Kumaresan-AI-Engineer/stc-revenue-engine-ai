"""Tavily (https://docs.tavily.com): web search and page extraction over its REST API."""

from typing import Any

import httpx

from revenue_engine_ai.web.ports import Page, SearchHit, SourceUnavailable
from revenue_engine_ai.web.urls import UnsafeUrl, check_public_url

NAME = "tavily"
MAX_RESULTS = 5
SNIPPET_CHARS = 500
# 429 is the rate limit; 432 and 433 are the key's plan limits. Retrying within a run cannot help any of them.
_LIMITS = {429, 432, 433, 434}


class TavilyClient:
    def __init__(
        self, api_key: str, http: httpx.AsyncClient, *, base_url: str, timeout_s: float, max_chars: int
    ) -> None:
        self._key = api_key
        self._http = http
        self._base = base_url.rstrip("/")
        self._timeout = timeout_s
        self._max_chars = max_chars

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._http.post(
                f"{self._base}{path}",
                json=body,
                headers={"Authorization": f"Bearer {self._key}"},
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise SourceUnavailable(NAME, "timed out") from exc
        except httpx.HTTPError as exc:
            raise SourceUnavailable(NAME, "could not be reached") from exc
        if response.status_code in (401, 403):
            raise SourceUnavailable(NAME, "rejected the API key", fatal=True)
        if response.status_code in _LIMITS:
            raise SourceUnavailable(NAME, "is at its rate or plan limit")
        if response.status_code >= 400:
            raise SourceUnavailable(NAME, f"answered with status {response.status_code}")
        try:
            data = response.json()
        except ValueError as exc:
            raise SourceUnavailable(NAME, "returned an unreadable answer") from exc
        if not isinstance(data, dict):
            raise SourceUnavailable(NAME, "returned an unreadable answer")
        return data

    async def search(self, query: str) -> list[SearchHit]:
        data = await self._post(
            "/search",
            {"query": query, "search_depth": "basic", "max_results": MAX_RESULTS, "include_answer": False},
        )
        hits: list[SearchHit] = []
        for item in data.get("results") or []:
            url = str(item.get("url") or "")
            try:
                check_public_url(url)
            except UnsafeUrl:
                continue  # never offer the agent an address it could not read
            hits.append(
                SearchHit(
                    title=str(item.get("title") or "")[:200],
                    url=url,
                    snippet=str(item.get("content") or "")[:SNIPPET_CHARS],
                    score=float(item.get("score") or 0.0),
                )
            )
        return hits

    async def fetch(self, url: str) -> Page:
        check_public_url(url)
        data = await self._post(
            "/extract",
            {
                "urls": [url],
                "extract_depth": "basic",
                "format": "markdown",
                "timeout": max(1.0, min(60.0, self._timeout)),
            },
        )
        # Even a 200 can carry the page in `failed_results`; both lists must be read.
        results = data.get("results") or []
        text = str(results[0].get("raw_content") or "") if results else ""
        return Page(url=url, text=text.strip()[: self._max_chars], provider=NAME)
