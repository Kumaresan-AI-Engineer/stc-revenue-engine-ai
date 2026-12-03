"""Settings from environment variables (RE_AI_ prefix). Infrastructure only: prompts, schemas and
thresholds that shape the output are versioned in code so a change is reviewed and evaluated."""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["minimal", "low", "medium", "high"]

# The Qdrant collection is created with this size; another embedding model needs a new collection and a
# re-index, never a silent change.
EMBEDDING_DIMENSIONS = 384
# Local, free embedding models (fastembed) and their vector size.
EMBEDDING_MODEL_DIMENSIONS = {"BAAI/bge-small-en-v1.5": 384, "sentence-transformers/all-MiniLM-L6-v2": 384}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RE_AI_", env_file=".env", extra="ignore", populate_by_name=True
    )

    env: Literal["local", "test", "staging", "production"] = "local"
    database_url: str = "postgresql+asyncpg://revenue_ai:revenue_ai@localhost:5433/revenue_ai"
    # Vector database (Qdrant). Empty URL: embedded, stored in qdrant_path; set a URL for a Qdrant server.
    qdrant_url: str = ""
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_path: str = ".qdrant"

    # There is no service-level AI key: a workspace's provider, model, address and key come from admin > AI
    # provider (settings in the service token, key in the secret store). These three are only the defaults a
    # workspace's own settings replace (workspace_llm.py); they are not read from the environment in practice.
    openai_base_url: str = ""
    llm_api: Literal["responses", "chat_completions"] = "responses"
    # Where the API stores a workspace's AI key (admin > AI provider). Same file as the API's
    # RE_SECRET_STORE_FILE. Required for any workspace whose provider needs a key.
    secret_store_file: str = ""
    # Must equal the API's RE_SECRET_STORE_PREFIX; the environment part of the path is `env` above.
    secret_store_prefix: str = ""
    # How long a workspace's client is reused before its key is read again (a saved change is seen at once,
    # because the token carries a new config version).
    workspace_llm_ttl_s: float = Field(default=300.0, ge=0)
    # Output budget per Chat Completions call, reasoning tokens included.
    max_output_tokens: int = Field(default=32000, ge=1024, le=128000)
    # Pinned snapshot: the same input must keep producing the same kind of output (determinism).
    chat_model: str = "gpt-5.5-2026-04-23"
    # Free and local (fastembed, ONNX on CPU): no key, and documents never leave the service.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str | None = None  # where the model is downloaded once; default: temp dir
    # Reasoning models take an effort instead of a temperature; leave empty for non-reasoning models.
    extraction_effort: ReasoningEffort | None = "medium"
    drafting_effort: ReasoningEffort | None = "medium"
    clarification_effort: ReasoningEffort | None = "low"
    review_effort: ReasoningEffort | None = "medium"
    # Reading an uploaded final proposal against the draft: a fact-finding task, kept fast (< 30 s).
    final_check_effort: ReasoningEffort | None = "low"
    # Reading a template's sections (and, for a template without headings, its images) once per upload.
    template_analysis_effort: ReasoningEffort | None = "low"
    # Writing the proposal's sections from the facts: the longest output, in the template's voice.
    section_writer_effort: ReasoningEffort | None = "medium"
    # Assumed answers and effort sizes: short, conservative picks.
    assumption_effort: ReasoningEffort | None = "low"
    sizing_effort: ReasoningEffort | None = "low"
    # Checking one typed answer while the user waits: kept as fast as possible.
    answer_check_effort: ReasoningEffort | None = "low"
    # Step 6 'Ask AI' turns a request into estimate actions while the user waits: kept fast.
    estimate_assistant_effort: ReasoningEffort | None = "low"
    # A case study from a past proposal: a story in the template's voice, written once per proposal.
    case_study_writer_effort: ReasoningEffort | None = "medium"
    # Ask AI answers a question about the workspace while the person waits: kept fast.
    workspace_assistant_effort: ReasoningEffort | None = "low"
    # Company research for outreach: a short, fact-finding task over a few web pages.
    research_effort: ReasoningEffort | None = "low"
    # Only sent when set, and only accepted by non-reasoning models (e.g. gpt-4.1).
    temperature: float | None = Field(default=None, ge=0, le=2)
    # Used instead of `temperature` when a person asks for a new draft of the same email (Regenerate), so it
    # reads differently. Same limit: reasoning models ignore it and are varied through the prompt instead.
    regenerate_temperature: float = Field(default=0.9, ge=0, le=2)
    request_timeout_s: float = 120.0
    # The provider check (POST /v1/provider/probe) gives up on a model that has not finished by then.
    provider_probe_timeout_s: float = Field(default=180.0, ge=5, le=900)
    max_parallel_llm_calls: int = Field(default=8, ge=1, le=64)

    # Shared HS256 secret with the backend (core/service_tokens.py there). Production moves to RS256
    # against the backend's JWKS (ARCHITECTURE §10).
    service_token_secret: SecretStr = SecretStr("")
    service_token_audience: str = "revenue-engine-ai"
    service_token_issuer: str = "revenue-engine-api"
    # Job callbacks are signed with this shared secret (HMAC-SHA256; the backend's RE_AI_CALLBACK_SECRET).
    callback_secret: SecretStr = SecretStr("")
    # A job's file_url must start with one of these (the backend's object storage), so a job can never make
    # this service fetch an arbitrary address.
    file_url_prefixes: list[str] = ["http://localhost:9000/", "http://127.0.0.1:9000/"]
    # Jobs run in this process, at most this many at once; the rest wait their turn.
    max_parallel_jobs: int = Field(default=4, ge=1, le=32)

    # Company research (outreach): web search and page reading go through hosted APIs, not this process.
    # Tavily is required for research; Firecrawl is an optional fallback for a page Tavily cannot read.
    # The standard vendor names work without the RE_AI_ prefix.
    tavily_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("RE_AI_TAVILY_API_KEY", "TAVILY_API_KEY")
    )
    firecrawl_api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("RE_AI_FIRECRAWL_API_KEY", "FIRECRAWL_API_KEY")
    )
    tavily_base_url: str = "https://api.tavily.com"
    firecrawl_base_url: str = "https://api.firecrawl.dev/v2"
    # Caps for one research run, so a company can never cost more than this.
    research_max_searches: int = Field(default=3, ge=1, le=10)
    research_max_fetches: int = Field(default=4, ge=0, le=10)
    research_max_page_chars: int = Field(default=8000, ge=500, le=50000)
    # A page shorter than this counts as unread (empty, blocked or rendered by script): the fallback is tried.
    research_min_page_chars: int = Field(default=400, ge=0, le=10000)
    research_timeout_s: float = Field(default=20.0, ge=1, le=60)
    # The same company is not researched again within this many hours (a bucket in the cache key).
    research_cache_hours: int = Field(default=6, ge=1, le=168)

    max_upload_mb: int = Field(default=25, ge=1, le=100)
    # Scanned PDF pages (no text layer) are read with OCR, at most this many per document.
    ocr_max_pages: int = Field(default=100, ge=0, le=500)


@lru_cache
def get_settings() -> Settings:
    return Settings()
