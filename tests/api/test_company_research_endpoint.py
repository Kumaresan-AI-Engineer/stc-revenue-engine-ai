"""Contract tests for company research (POST /v1/outreach/research): status codes, body shape, the cache and
the clear error when no search key is set."""

from typing import Any

from conftest import Env

from revenue_engine_ai.llm.ports import AgentCall, Tool
from revenue_engine_ai.web.ports import SearchHit
from revenue_engine_ai.web.providers import NOT_CONFIGURED, get_web_research

RESEARCH = "/v1/outreach/research"
ABOUT = "https://acme.com/about"
BODY = {"company": "Acme Cold Chain", "website": "https://www.acme.com"}


def _profile() -> dict[str, Any]:
    fact = {"source_url": ABOUT}
    return {
        "company_name": {"value": "Acme Cold Chain", **fact},
        "industry": {"value": "Logistics", **fact},
        "size": {"value": "unknown", "source_url": None},
        "location": {"value": "Riga, Latvia", **fact},
        "priorities": [{"value": "Cutting waste in cold storage", **fact}],
        "signals": [],
    }


def _script(env: Env) -> None:
    env.web.hits = [SearchHit("About", ABOUT, "Acme", 0.9)]
    env.web.pages = {ABOUT: "Acme Cold Chain is based in Riga, Latvia."}

    async def script(call: AgentCall[Any], tools: dict[str, Tool]) -> dict[str, Any]:
        await tools["search_web"].run({"query": "Acme Cold Chain acme.com"})
        await tools["read_page"].run({"url": ABOUT})
        return _profile()

    env.llm.on_tools("company_research", script)


async def test_it_needs_a_service_token(env: Env) -> None:
    r = await env.client.post(RESEARCH, json=BODY)
    assert r.status_code == 401
    assert r.headers["content-type"].startswith("application/problem+json")


async def test_the_company_and_website_are_required(env: Env) -> None:
    for body in ({}, {"company": "Acme"}, {"website": "acme.com"}, {"company": "", "website": "acme.com"}):
        r = await env.client.post(RESEARCH, json=body, headers=env.auth())
        assert r.status_code == 422, body


async def test_it_returns_each_fact_with_its_source_and_unknown_where_the_web_is_silent(env: Env) -> None:
    _script(env)
    r = await env.client.post(RESEARCH, json=BODY, headers=env.auth())
    assert r.status_code == 200
    body = r.json()
    assert body["location"] == {"value": "Riga, Latvia", "source_url": ABOUT}
    assert body["size"] == {"value": "unknown", "source_url": None}
    assert body["priorities"] == [{"value": "Cutting waste in cold storage", "source_url": ABOUT}]
    assert body["signals"] == []
    assert body["meta"]["cached"] is False
    assert body["meta"]["prompt_versions"] == {"company_research": "company-research-v1"}


async def test_the_second_ask_for_the_same_company_is_cached(env: Env) -> None:
    _script(env)
    await env.client.post(RESEARCH, json=BODY, headers=env.auth())
    r = await env.client.post(RESEARCH, json={**BODY, "website": "acme.com"}, headers=env.auth())
    assert r.json()["meta"]["cached"] is True
    assert env.llm.count("company_research") == 1 and len(env.web.queries) == 1


async def test_another_workspace_does_not_see_the_cached_research(env: Env) -> None:
    import uuid

    _script(env)
    await env.client.post(RESEARCH, json=BODY, headers=env.auth())
    r = await env.client.post(RESEARCH, json=BODY, headers=env.auth(uuid.uuid4()))
    assert r.json()["meta"]["cached"] is False


async def test_a_private_website_is_a_rule_violation(env: Env) -> None:
    r = await env.client.post(
        RESEARCH, json={"company": "Acme", "website": "http://localhost:8080"}, headers=env.auth()
    )
    assert r.status_code == 422 and r.json()["rule"] == "website"
    assert env.llm.calls == []


async def test_without_a_Tavily_key_the_error_is_clear_and_the_model_is_never_asked(env: Env) -> None:
    env.app.dependency_overrides.pop(get_web_research)  # the real dependency, whose key is empty in tests
    r = await env.client.post(RESEARCH, json=BODY, headers=env.auth())
    assert r.status_code == 422
    body = r.json()
    assert body["rule"] == NOT_CONFIGURED and "TAVILY_API_KEY" in body["detail"]
    assert env.llm.calls == []
