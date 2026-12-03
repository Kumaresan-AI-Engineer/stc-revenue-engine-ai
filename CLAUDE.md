# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Revenue Engine — AI service

AI side of the proposal builder; the backend is `stc-revenue-engine-api` (sibling repo) and its `CLAUDE.md`
engineering standards apply here too. `README.md` describes the agents, endpoints and what is not done yet.

## Commands

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
docker compose up -d                                  # Postgres 16 on 5433 (Qdrant is embedded)
.venv/Scripts/python -m alembic upgrade head
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .
.venv/Scripts/python -m mypy src
.venv/Scripts/python -m pytest                        # single: pytest tests/api/test_api.py::test_name
.venv/Scripts/python -m uvicorn revenue_engine_ai.main:app --app-dir src --reload --port 8001
```

`tests/integration` needs the migrated database and is **skipped silently** without it. Everything else runs on
fakes (`tests/fakes.py`: scripted `FakeLLM`, word-hash `FakeEmbedder`, in-memory stores) wired through
`dependency_overrides` in `tests/conftest.py`; no test calls OpenAI.

## How it fits together

All code is the `revenue_engine_ai` package under `src/` (src layout); import it as
`from revenue_engine_ai.<layer>...`, and test helpers as `from tests.fakes import ...`. The paths below are
relative to `src/revenue_engine_ai/`.

- **Layers:** `api/router.py` (HTTP only) → `services/` (one use-case per step: analyse, library, drafting,
  clarification, final_check; `services/jobs.py` runs asynchronous jobs: a new job type is an entry in
  `HANDLERS`, events are signed with `core/signing.py`) → `agents/` (prompt + output schema + pure `check`) and `store/` (Qdrant + Postgres). `rules/` and
  `documents/` are pure. Agents depend on `llm/ports.py` (`LLM`, `Embedder`), never on OpenAI directly;
  `llm/openai_provider.py` (Responses API) and `llm/chat_completions_provider.py` (gateways such as Yantra,
  `RE_AI_LLM_API=chat_completions`) are the only files that import `openai`.
- **Every agent result goes:** agent → code `check` → `agents/review.py` → one retry with the problems as notes →
  drop / `needs_person`. Keep that shape when adding an agent.
- **Determinism is a feature:** changing a prompt means bumping its `PROMPT_VERSION` (part of every cache key);
  changing the embedding model needs a new migration (vector size) and a re-index; search order must stay
  stable (ties by id). Results are cached in `result_cache` keyed by everything that shaped them.
- **Tenancy:** the workspace comes only from the service JWT (`core/security.py`, `aud` and `iss` checked); every
  store method takes it. A job's file is fetched only from `RE_AI_FILE_URL_PREFIXES`.
  The drafting tools can only reach the selected entries. Company research reads the web only through the hosted
  search sources (`web/`: Tavily, Firecrawl as a fallback), never from this process: it may read only URLs its own
  searches returned, `web/urls.py` refuses non-public addresses, its request holds the company name and website
  only (nothing internal reaches a query), and it needs `TAVILY_API_KEY` (no answer from model memory without it).
- **Hard rules:** no prices (amounts are redacted at indexing, pricing questions are skipped, amounts in output
  fail the check); estimates stay in the backend.
- **OpenAI SDK is 3.x:** `responses.parse(text_format=...)`, `store=False` with encrypted reasoning carried
  between tool turns. Check the installed SDK before changing call shapes.

## Claude Code skills

Project skills in `.claude/skills/` (committed): `/simplify` (tidy what changed), `/code-review` (bugs),
`/security-review` (vulnerabilities, report-only), `/run` (start the service and check a change),
`/new-agent` (add or change an agent the way the others are built). Usual order before a pull request:
`/simplify`, `/code-review`, `/security-review` for sensitive changes, then `/run`.
