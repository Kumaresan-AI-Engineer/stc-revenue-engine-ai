"""FastAPI dependency that hands out the research sources; tests override it."""

from functools import lru_cache

import httpx
from fastapi import Depends

from revenue_engine_ai.core.config import Settings, get_settings
from revenue_engine_ai.core.errors import RuleViolation
from revenue_engine_ai.web.composite import WebResearchGateway
from revenue_engine_ai.web.firecrawl import FirecrawlClient
from revenue_engine_ai.web.ports import WebResearch
from revenue_engine_ai.web.tavily import TavilyClient

NOT_CONFIGURED = "research_not_configured"


@lru_cache
def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient()


def build_web_research(settings: Settings) -> WebResearch:
    """One gateway per research run (it remembers that run's search results)."""
    tavily_key = settings.tavily_api_key.get_secret_value()
    if not tavily_key:
        # Research never falls back to what the model remembers: that is how a made-up profile happens.
        raise RuleViolation(
            NOT_CONFIGURED,
            "Company research is not set up: the AI service has no TAVILY_API_KEY. Ask an administrator "
            "to add it.",
        )
    timeout, chars = settings.research_timeout_s, settings.research_max_page_chars
    tavily = TavilyClient(
        tavily_key, _http(), base_url=settings.tavily_base_url, timeout_s=timeout, max_chars=chars
    )
    firecrawl_key = settings.firecrawl_api_key.get_secret_value()
    firecrawl = (
        FirecrawlClient(
            firecrawl_key, _http(), base_url=settings.firecrawl_base_url, timeout_s=timeout, max_chars=chars
        )
        if firecrawl_key
        else None
    )
    return WebResearchGateway(tavily, firecrawl, min_page_chars=settings.research_min_page_chars)


def get_web_research(settings: Settings = Depends(get_settings)) -> WebResearch:
    return build_web_research(settings)
