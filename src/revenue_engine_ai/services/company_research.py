"""Company research for outreach: what the web says about a company, with a source for every fact."""

import time

from revenue_engine_ai.agents import company_research as agent
from revenue_engine_ai.api.schemas import CompanyProfile, CompanyResearchRequest, CompanyResearchResponse
from revenue_engine_ai.core.config import Settings
from revenue_engine_ai.core.errors import RuleViolation, UpstreamError
from revenue_engine_ai.core.security import ServiceContext
from revenue_engine_ai.llm.ports import LLM, Usage
from revenue_engine_ai.rules.text import stable_hash
from revenue_engine_ai.services import common
from revenue_engine_ai.store.ports import ResultCache
from revenue_engine_ai.web.ports import WebResearch
from revenue_engine_ai.web.urls import UnsafeUrl, domain_of

VERSIONS = {"company_research": agent.PROMPT_VERSION}
KIND = "company_research"


def _bucket(settings: Settings) -> int:
    """The result cache has no expiry, so the hour window is part of the key: the same company is not
    researched twice within `research_cache_hours`, and is researched again after it."""
    return int(time.time() // (settings.research_cache_hours * 3600))


def _found_something(profile: CompanyProfile) -> bool:
    facts = [profile.company_name, profile.industry, profile.size, profile.location]
    facts += profile.priorities + profile.signals
    return any(f.value != agent.UNKNOWN for f in facts)


async def research_company(
    ctx: ServiceContext,
    req: CompanyResearchRequest,
    llm: LLM,
    web: WebResearch,
    cache: ResultCache,
    settings: Settings,
) -> CompanyResearchResponse:
    try:
        domain = domain_of(req.website)
    except UnsafeUrl as exc:
        raise RuleViolation("website", f"The company website cannot be researched: {exc}") from exc
    company = " ".join(req.company.split())

    key = stable_hash("company_research", domain, company.casefold(), _bucket(settings), llm.model, VERSIONS)
    if cached := await cache.get(ctx.workspace_id, key):
        return CompanyResearchResponse(**cached, meta=common.meta(llm.model, VERSIONS, Usage(), cached=True))

    usage = Usage()
    sources = agent.Sources(web, settings.research_max_searches, settings.research_max_fetches)

    async def attempt(notes: list[str]) -> tuple[CompanyProfile | None, list[str]]:
        done = await agent.research(llm, company, domain, sources, notes, settings.research_effort)
        usage.add(done.usage)
        return agent.check(done.value, sources.found)

    profile, problems = await attempt([])
    if profile is None:
        # The retry shares the first run's caps, so a company can never cost more than they allow.
        profile, problems = await attempt(problems)
    if not sources.searched_ok:
        # Nothing was searched, or every search failed: an all-"unknown" profile would only hide that.
        raise UpstreamError("Company research could not reach its web sources. Try again in a moment.")
    if profile is None:
        raise RuleViolation("company_research", " ".join(problems) or "The research could not be checked.")

    if _found_something(profile):
        await cache.put(ctx.workspace_id, key, KIND, profile.model_dump())
    return CompanyResearchResponse(
        **profile.model_dump(), meta=common.meta(llm.model, VERSIONS, usage, cached=False)
    )
