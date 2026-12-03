"""What the research agent needs from the web: search it and read a page. The agent depends on this
interface only, so the vendors behind it (Tavily, Firecrawl) can change and tests run without a network."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str
    score: float


@dataclass(frozen=True)
class Page:
    url: str
    text: str  # empty when the page could not be read
    provider: str  # which vendor served it (logged, and handy when a result looks wrong)


class SourceUnavailable(Exception):
    """A vendor could not answer: a timeout, a rate limit, an error status. `fatal` means retrying or trying
    another page cannot help (the key is rejected), so the run stops with a clear error."""

    def __init__(self, provider: str, reason: str, *, fatal: bool = False) -> None:
        super().__init__(f"{provider} {reason}")
        self.provider = provider
        self.reason = reason
        self.fatal = fatal


class WebResearch(Protocol):
    async def search(self, query: str) -> list[SearchHit]:
        """The best pages for the query, most relevant first."""
        ...

    async def fetch(self, url: str) -> Page:
        """The text of one page. An empty `text` means nothing could be read from it."""
        ...
