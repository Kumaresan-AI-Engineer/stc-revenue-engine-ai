"""Pin the environment before the app is imported, and wire every external dependency to a fake."""

import os

os.environ.update(
    {
        "RE_AI_ENV": "test",
        "RE_AI_SERVICE_TOKEN_SECRET": "test-secret-that-is-long-enough-for-hs256",
        "RE_AI_CALLBACK_SECRET": "test-callback-secret-long-enough-1234",
        "RE_AI_FILE_URL_PREFIXES": '["http://storage.test/"]',
        "RE_AI_OCR_MAX_PAGES": "0",
        # Research keys are never taken from the developer's own environment.
        "RE_AI_TAVILY_API_KEY": "",
        "RE_AI_FIRECRAWL_API_KEY": "",
    }
)

import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
import pytest
from fastapi import FastAPI

from revenue_engine_ai.core.config import get_settings
from revenue_engine_ai.llm.providers import get_embedder, get_llm, get_probe_llm_builder
from revenue_engine_ai.main import create_app
from revenue_engine_ai.services.jobs import JobDeps, JobRunner, get_job_runner
from revenue_engine_ai.services.vectors import Vectorizer, vectorizer
from revenue_engine_ai.store.postgres import library_index, result_cache
from revenue_engine_ai.web.providers import get_web_research

from tests.fakes import (
    FakeEmbedder,
    FakeLLM,
    FakeWeb,
    InMemoryEmbeddingCache,
    InMemoryIndex,
    InMemoryJobStore,
    InMemoryResultCache,
)


def token(workspace_id: uuid.UUID, **overrides: object) -> str:
    settings = get_settings()
    claims: dict[str, object] = {
        "workspace_id": str(workspace_id),
        "actor_id": str(uuid.uuid4()),
        "aud": settings.service_token_audience,
        "iss": settings.service_token_issuer,
        "exp": int(time.time()) + 60,
        "can_see_restricted": False,
    }
    claims.update(overrides)
    return jwt.encode(claims, settings.service_token_secret.get_secret_value(), algorithm="HS256")


@dataclass
class Outside:
    """What the jobs reach over HTTP: files to download, and the backend's callback (which records what it
    got and answers with the next scripted status, 200 when none is left)."""

    files: dict[str, bytes] = field(default_factory=dict)
    callbacks: list[httpx.Request] = field(default_factory=list)
    callback_statuses: list[int] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET":
            data = self.files.get(url)
            return httpx.Response(200, content=data) if data is not None else httpx.Response(403)
        self.callbacks.append(request)
        return httpx.Response(self.callback_statuses.pop(0) if self.callback_statuses else 200)

    def events(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.callbacks]


@dataclass
class Env:
    client: httpx.AsyncClient
    llm: FakeLLM
    embedder: FakeEmbedder
    index: InMemoryIndex
    results: InMemoryResultCache
    workspace_id: uuid.UUID
    jobs: JobRunner
    outside: Outside
    web: FakeWeb
    app: FastAPI

    def auth(self, workspace_id: uuid.UUID | None = None, **claims: object) -> dict[str, str]:
        return {"Authorization": f"Bearer {token(workspace_id or self.workspace_id, **claims)}"}


@pytest.fixture
async def env() -> AsyncIterator[Env]:
    app = create_app()
    llm, embedder = FakeLLM(), FakeEmbedder()
    index, embeddings, results = InMemoryIndex(), InMemoryEmbeddingCache(), InMemoryResultCache()
    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_probe_llm_builder] = lambda: lambda **_settings: llm
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[library_index] = lambda: index
    app.dependency_overrides[result_cache] = lambda: results
    web = FakeWeb()
    app.dependency_overrides[get_web_research] = lambda: web
    app.dependency_overrides[vectorizer] = lambda: Vectorizer(embedder, embeddings)
    outside = Outside()
    http = httpx.AsyncClient(transport=httpx.MockTransport(outside.handle))
    jobs = JobRunner(InMemoryJobStore(), JobDeps(get_settings(), http, lambda _ctx: llm, results), (0.0, 0.0))
    app.dependency_overrides[get_job_runner] = lambda: jobs
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://ai") as client:
        yield Env(client, llm, embedder, index, results, uuid.uuid4(), jobs, outside, web, app)
