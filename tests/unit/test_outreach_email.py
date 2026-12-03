"""The outreach writer's budget, retry and failure detail, without a model."""

import json
import uuid

import pytest

from revenue_engine_ai.api.schemas import OutreachEmailDraftRequest, OutreachReference
from revenue_engine_ai.core.config import Settings
from revenue_engine_ai.core.errors import RuleViolation
from revenue_engine_ai.core.security import ServiceContext
from revenue_engine_ai.services import outreach_email

from tests.fakes import FakeLLM, InMemoryResultCache, approve_all

REQUEST = OutreachEmailDraftRequest(
    recipient_name="Katrin Vogel",
    recipient_title="Head of Operations",
    company="Baltic Cold Chain",
    industry="Logistics",
    notes="",
    known=[],
    priorities=["Operational efficiency"],
    signals=["New depot"],
    goal="share",
    tone="Consultative",
    length="medium",
    variant="A",
    sender_name="Sri",
    references=[
        OutreachReference(
            client="Harbourline Ports",
            title="Port operations platform",
            year=2025,
            outcome="",
            shared=["Analytics"],
        )
    ],
)


def _ctx() -> ServiceContext:
    return ServiceContext(
        workspace_id=uuid.uuid4(),
        actor_id=uuid.uuid4(),
        can_see_restricted=False,
        request_id=None,
    )


def _email(words: int) -> dict[str, object]:
    text = " ".join(["word"] * words)
    return {
        "subject": "An analytics idea for Baltic Cold Chain",
        "paragraphs": [
            {"text": text, "references": [1]},
            {"text": text, "references": [1]},
            {"text": text, "references": [1]},
        ],
    }


async def test_the_brief_carries_the_word_budget_and_a_grounded_email_passes() -> None:
    llm = FakeLLM()
    llm.on("outreach_email", lambda call: _email(30))
    llm.on("review", approve_all)

    result = await outreach_email.draft_email(_ctx(), REQUEST, llm, InMemoryResultCache(), Settings())

    assert "Word budget: aim for about 110 words and never exceed 130 words" in llm.calls[0].input
    assert result.subject == "An analytics idea for Baltic Cold Chain"
    assert result.cited_references == [1]
    assert "{{c1}}" in result.body


async def test_an_over_budget_draft_is_retried_with_the_reason() -> None:
    llm = FakeLLM()
    calls = 0

    def write(call: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _email(50 if calls == 1 else 30)

    llm.on("outreach_email", write)
    llm.on("review", approve_all)

    result = await outreach_email.draft_email(_ctx(), REQUEST, llm, InMemoryResultCache(), Settings())

    assert llm.count("outreach_email") == 2
    assert "Fix these issues in the next draft" in llm.calls[1].input
    assert "at most 130 words" in llm.calls[1].input
    assert "{{c1}}" in result.body


async def test_a_draft_that_stays_over_budget_reports_the_reason() -> None:
    llm = FakeLLM()
    llm.on("outreach_email", lambda call: _email(50))
    llm.on("review", approve_all)

    with pytest.raises(RuleViolation) as caught:
        await outreach_email.draft_email(_ctx(), REQUEST, llm, InMemoryResultCache(), Settings())

    assert caught.value.extra["rule"] == "outreach_email"
    assert "130 words" in caught.value.detail
    assert llm.count("review") == 0


async def test_a_review_that_keeps_rejecting_returns_a_grounded_fallback() -> None:
    llm = FakeLLM()
    llm.on(
        "outreach_email",
        lambda call: {
            "subject": "A customized idea for Baltic Cold Chain",
            "paragraphs": [
                {
                    "text": "We have experience with creating effective dashboards.",
                    "references": [1],
                },
                {"text": "Would a short call help?", "references": []},
            ],
        },
    )
    llm.on(
        "review",
        lambda call: {
            "verdicts": [
                {"id": item["id"], "supported": False, "reason": "Not supported."}
                for item in json.loads(call.input)
            ]
        },
    )

    result = await outreach_email.draft_email(_ctx(), REQUEST, llm, InMemoryResultCache(), Settings())

    assert result.subject == "A note for Baltic Cold Chain"
    assert "Harbourline Ports" in result.body
    assert "Port operations platform" in result.body
    assert "{{c1}}" in result.body
    assert result.cited_references == [1]
    assert "customized" not in result.body.lower()
    assert "dashboards" not in result.body.lower()


async def test_the_fallback_uses_the_shared_tag_when_there_is_no_outcome() -> None:
    request = REQUEST.model_copy(
        update={
            "recipient_name": "Alan walker",
            "company": "Softsuave",
            "goal": "call",
            "tone": "Warm",
            "length": "short",
            "references": [
                OutreachReference(
                    client="Multi-Complex",
                    title="Zvent",
                    year=2026,
                    outcome="",
                    shared=["Analytics"],
                )
            ],
        }
    )
    llm = FakeLLM()
    llm.on(
        "outreach_email",
        lambda call: {
            "subject": "A customized idea for Softsuave",
            "paragraphs": [
                {
                    "text": "We have experience with creating effective dashboards.",
                    "references": [1],
                },
                {"text": "Would a short call help?", "references": []},
            ],
        },
    )
    llm.on(
        "review",
        lambda call: {
            "verdicts": [
                {"id": item["id"], "supported": False, "reason": "Not supported."}
                for item in json.loads(call.input)
            ]
        },
    )

    result = await outreach_email.draft_email(_ctx(), request, llm, InMemoryResultCache(), Settings())

    assert result.subject == "A note for Softsuave"
    assert "We worked with Multi-Complex on Zvent." in result.body
    assert "The shared focus was Analytics." in result.body
    assert result.cited_references == [1]
    assert "customized" not in result.body.lower()
    assert "dashboards" not in result.body.lower()


def _numbered_drafts(llm: FakeLLM) -> None:
    """Each model call writes a different subject, so which draft is returned shows which call made it."""

    def draft(call: object) -> dict[str, object]:
        email = _email(30)
        email["subject"] = f"Draft number {llm.count('outreach_email')}"
        return email

    llm.on("outreach_email", draft)
    llm.on("review", approve_all)


async def test_regenerate_skips_the_saved_draft_and_a_new_draft_replaces_it() -> None:
    llm, cache, ctx = FakeLLM(), InMemoryResultCache(), _ctx()
    _numbered_drafts(llm)
    first = await outreach_email.draft_email(ctx, REQUEST, llm, cache, Settings())
    assert first.subject == "An analytics idea for Baltic Cold Chain" or first.subject == "Draft number 1"
    again = await outreach_email.draft_email(ctx, REQUEST, llm, cache, Settings())
    assert again.meta.cached is True and again.subject == first.subject
    assert llm.count("outreach_email") == 1

    new = await outreach_email.draft_email(
        ctx, REQUEST.model_copy(update={"regenerate": True}), llm, cache, Settings()
    )
    assert new.meta.cached is False and new.subject == "Draft number 2"
    assert llm.count("outreach_email") == 2

    # The flag is not part of the key: the next ordinary ask returns the regenerated draft.
    after = await outreach_email.draft_email(ctx, REQUEST, llm, cache, Settings())
    assert after.meta.cached is True and after.subject == "Draft number 2"
    assert llm.count("outreach_email") == 2


async def test_regenerate_twice_gives_a_new_draft_each_time() -> None:
    llm, cache, ctx = FakeLLM(), InMemoryResultCache(), _ctx()
    _numbered_drafts(llm)
    regenerate = REQUEST.model_copy(update={"regenerate": True})
    subjects = [
        (await outreach_email.draft_email(ctx, regenerate, llm, cache, Settings())).subject for _ in range(3)
    ]
    assert subjects == ["Draft number 1", "Draft number 2", "Draft number 3"]


async def test_the_flag_reaches_the_model_as_words_and_a_temperature_not_as_a_field() -> None:
    llm, cache, ctx = FakeLLM(), InMemoryResultCache(), _ctx()
    _numbered_drafts(llm)
    await outreach_email.draft_email(ctx, REQUEST, llm, cache, Settings())
    await outreach_email.draft_email(
        ctx, REQUEST.model_copy(update={"regenerate": True}), llm, cache, Settings(regenerate_temperature=0.7)
    )
    ordinary, regenerated = llm.calls[0], [c for c in llm.calls if c.agent == "outreach_email"][1]
    assert ordinary.temperature is None and regenerated.temperature == 0.7
    assert '"regenerate"' not in regenerated.input and "regenerate" not in ordinary.input
    assert "new version of an email" in regenerated.input and "new version" not in ordinary.input
