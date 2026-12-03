"""The backend ↔ AI service contract (v1). The backend regenerates its client models from
/openapi.json, so every request and response is typed here."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from revenue_engine_ai.agents.clarification import ClientQuestion
from revenue_engine_ai.agents.estimate_assistant import ActionKind as EstimateActionKind
from revenue_engine_ai.agents.extraction import CatalogueFeature
from revenue_engine_ai.agents.sizing import SizeClass
from revenue_engine_ai.rules.matching import DEFAULT_MATCH_THRESHOLD, SEARCH_DEFAULT_THRESHOLD

Id = Field(min_length=1, max_length=64)


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    calls: int
    tool_calls: int


class Meta(BaseModel):
    """What produced the result, for the backend's trace and usage records."""

    model: str
    prompt_versions: dict[str, str]
    usage: UsageOut
    cached: bool


class Problem(BaseModel):
    item: str
    reason: str


# ---- Analyse (Requirement Extraction Agent) ---------------------------------------


class AnalyseRequest(BaseModel):
    catalogue: list[CatalogueFeature] = Field(min_length=1, max_length=500)


class CoreFeature(BaseModel):
    key: str
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(description="Words copied from the document.")
    page: int


class StandardEvidence(BaseModel):
    key: str
    evidence: str
    page: int


class Unmatched(BaseModel):
    """A requirement no catalogue entry covers: a custom requirement for the backend."""

    label: str
    evidence: str
    page: int


class RfpQuestionOut(BaseModel):
    text: str
    page: int
    evidence: str


class RequiredDocumentOut(BaseModel):
    name: str
    evidence: str
    page: int


class UnclearPointOut(BaseModel):
    topic: str
    question: str
    evidence: str
    page: int


class AnalyseResult(BaseModel):
    """What the Requirement Extraction Agent read from an RFP, every item with its quote and page."""

    summary: str
    core: list[CoreFeature] = Field(description="Catalogue keys of core (non-commodity) features.")
    standard: list[str] = Field(description="Catalogue keys of commodity features.")
    standard_evidence: list[StandardEvidence]
    unmatched: list[Unmatched]
    due_date: str | None
    start_date: str | None
    budget_hint: str | None
    client: str | None
    questions: list[RfpQuestionOut]
    required_documents: list[str]
    documents: list[RequiredDocumentOut] = Field(description="required_documents with their evidence.")
    unclear_points: list[UnclearPointOut]
    rejected: list[Problem]  # dropped after the checks; worth a human look
    ocr: bool = Field(description="Some pages were scans, read with OCR.")
    pages: int


class AnalyseResponse(AnalyseResult):
    meta: Meta


# ---- Asynchronous jobs -------------------------------------------------------------


class JobSubmission(BaseModel):
    """POST /v1/jobs. `input` is validated against the job type's own input model."""

    type: str = Field(min_length=1, max_length=40)
    input: dict[str, Any]
    callback_url: str = Field(min_length=1, max_length=2000)
    idempotency_key: str = Field(min_length=1, max_length=200)
    priority: Literal["interactive", "batch"] = "interactive"


class JobAccepted(BaseModel):
    job_id: str


class JobOut(BaseModel):
    job_id: str
    type: str
    status: Literal["queued", "running", "succeeded", "failed"]
    error: str | None


class RfpAnalysisInput(BaseModel):
    """Input of the rfp_analysis job."""

    file_url: str = Field(min_length=1, max_length=4000, description="Signed link; expires in minutes.")
    filename: str = Field(min_length=1, max_length=300)
    mode: Literal["upload_rfp", "upload_req", "paste"] = "upload_rfp"
    client: str = Field("", max_length=200)
    industry: str = Field("", max_length=100)
    engagement_model: str = Field("", max_length=60)
    catalogue: list[CatalogueFeature] = Field(min_length=1, max_length=500)


class TemplateExtractInput(BaseModel):
    """Input of the template_extract job: a proposal or case study template (DOCX) to read."""

    file_url: str = Field(min_length=1, max_length=4000, description="Signed link; expires in minutes.")
    filename: str = Field(min_length=1, max_length=300)
    kind: Literal["proposal", "case_study"] = "proposal"


# ---- Library (indexer + semantic search) -------------------------------------------


class EntryMetaIn(BaseModel):
    client: str = Field(max_length=200)
    title: str = Field(max_length=300)
    industry: str = Field(max_length=60)
    outcome: Literal["won", "lost", "pending"]
    year: int = Field(ge=1990, le=2100)
    summary: str = Field("", max_length=4000)


class DocumentMetaIn(BaseModel):
    """A standalone document (a case study, or any other file the workspace keeps), not part of a bid."""

    kind: Literal["casestudy", "other"]
    client: str = Field("", max_length=200)
    title: str = Field(max_length=300)
    industry: str = Field("Other", max_length=60)
    year: int = Field(ge=1990, le=2100)


class IndexResponse(BaseModel):
    entry_id: str
    passages: int
    content_hash: str
    unchanged: bool


class RequirementText(BaseModel):
    key: str = Id
    text: str = Field(min_length=1, max_length=500)


class SimilarRequest(BaseModel):
    requirements: list[RequirementText] = Field(default_factory=list, max_length=100)
    rfp_summary: str | None = Field(None, max_length=4000)
    entry_ids: list[str] | None = Field(None, max_length=1000)  # candidates; None = whole library
    top_k: int = Field(3, ge=1, le=10)
    threshold: float = Field(DEFAULT_MATCH_THRESHOLD, ge=0, le=1)
    include_documents: bool = Field(
        False,
        description="Also look for each requirement in the workspace's case studies and reference "
        "documents (`documents` of each requirement). They are supporting evidence, never past bids: "
        "`entry_ids` does not narrow them.",
    )


class PassageMatch(BaseModel):
    entry_id: str
    similarity: float
    passage_id: str
    page: int
    text: str


class DocumentMatch(BaseModel):
    """A case study or reference document that covers a requirement, with the passage that does."""

    entry_id: str = Field(description="The document's id (its Drive file), not a library entry.")
    kind: str = Field(description="`casestudy` or `other` (a reference document).")
    client: str
    title: str
    year: int
    similarity: float
    passage_id: str
    page: int
    text: str


class RequirementMatches(BaseModel):
    key: str
    matches: list[PassageMatch]
    documents: list[DocumentMatch] = Field(default_factory=list)


class ProjectSimilarity(BaseModel):
    entry_id: str
    similarity: float


class SimilarResponse(BaseModel):
    requirements: list[RequirementMatches]
    projects: list[ProjectSimilarity]
    embedding_model: str


# ---- Document search (reports) ------------------------------------------------------------


class SearchRequest(BaseModel):
    """Semantic search over the workspace's indexed documents. An empty filter does not narrow."""

    query: str = Field(min_length=1, max_length=500)
    kinds: list[Literal["proposal", "casestudy", "other"]] = Field(default_factory=list, max_length=3)
    outcomes: list[Literal["won", "lost", "pending"]] = Field(default_factory=list, max_length=3)
    industries: list[Annotated[str, Field(min_length=1, max_length=60)]] = Field(
        default_factory=list, max_length=20
    )
    year_from: int | None = Field(None, ge=1990, le=2100)
    year_to: int | None = Field(None, ge=1990, le=2100)
    threshold: float = Field(SEARCH_DEFAULT_THRESHOLD, ge=0, le=1)
    limit: int = Field(25, ge=1, le=100, description="At most this many documents, best first.")
    passages_per_document: int = Field(2, ge=1, le=3)

    @model_validator(mode="after")
    def _years_are_ordered(self) -> "SearchRequest":
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from is after year_to")
        return self


class SearchPassage(BaseModel):
    passage_id: str
    section: str
    page: int
    similarity: float
    text: str


class SearchResult(BaseModel):
    entry_id: str
    kind: Literal["proposal", "casestudy", "other"]
    client: str
    title: str
    industry: str
    outcome: Literal["won", "lost", "pending"]
    year: int
    similarity: float = Field(description="The best passage's similarity (0 to 1).")
    passages: list[SearchPassage]


class SearchResponse(BaseModel):
    results: list[SearchResult]
    candidates: int = Field(description="Documents the filters left, all of which were searched.")
    threshold: float
    embedding_model: str


# ---- Draft answers (Response Drafting Agent + Review Agent) -------------------------


class QuestionIn(BaseModel):
    id: str = Id
    text: str = Field(min_length=1, max_length=2000)
    draftable: bool = True  # the backend sets False for items a person must write


class DraftAnswersRequest(BaseModel):
    questions: list[QuestionIn] = Field(min_length=1, max_length=40)
    selected_entry_ids: list[str] = Field(default_factory=list, max_length=10)
    rfp_summary: str = Field("", max_length=4000)
    requirements: list[str] = Field(default_factory=list, max_length=100)
    include_documents: bool = Field(
        False,
        description="Also draft from the workspace's case studies and reference documents (certificates, "
        "policies, capability decks), next to the selected proposals. Without selected proposals this is the "
        "only source.",
    )

    @model_validator(mode="after")
    def _has_a_source(self) -> "DraftAnswersRequest":
        if not self.selected_entry_ids and not self.include_documents:
            raise ValueError("Select at least one proposal, or include the documents.")
        return self


class ClaimOut(BaseModel):
    statement: str
    passage_id: str
    entry_id: str
    page: int
    quote: str


DraftStatus = Literal["drafted", "needs_person", "skipped_pricing", "skipped"]


class CitationOut(BaseModel):
    """Where a drafted answer comes from, for the reviewer to verify (HL-04)."""

    source_id: str = Field(description="The library entry id; for a case study or reference, its document.")
    kind: str = Field(
        "proposal", description="`proposal` (a past bid), `casestudy` or `other` (a reference document)."
    )
    title: str = Field(description="Client — title (year).")
    quote: str
    page: int
    passage_id: str


class AnswerOut(BaseModel):
    id: str
    status: DraftStatus
    answer: str
    claims: list[ClaimOut]
    reason: str
    confidence: float = Field(0.0, ge=0, le=1, description="0 unless drafted.")
    no_confident_source: bool = Field(False, description="True when no past proposal answers it.")
    citations: list[CitationOut] = Field(default_factory=list)


class DraftAnswersResponse(BaseModel):
    answers: list[AnswerOut]
    meta: Meta


# ---- Client queries (Clarification Agent + Review Agent) ----------------------------


class RequirementIn(BaseModel):
    key: str = Id
    label: str = Field(min_length=1, max_length=300)
    covered: bool


class UnclearIn(BaseModel):
    id: str = Id
    text: str = Field(min_length=1, max_length=1000)


class ClientQueriesRequest(BaseModel):
    requirements: list[RequirementIn] = Field(max_length=100)
    unclear_points: list[UnclearIn] = Field(default_factory=list, max_length=50)
    engagement_model: str = Field(max_length=60)
    existing_questions: list[str] = Field(default_factory=list, max_length=100)
    existing_assumptions: list[str] = Field(default_factory=list, max_length=100)
    limit: int = Field(12, ge=1, le=12, description="At most this many questions (Suggest with AI: 3).")


class ClientQueriesResponse(BaseModel):
    questions: list[ClientQuestion]
    dropped: list[str]
    meta: Meta


# ---- Final proposal check (Final Proposal Check Agent) -----------------------------


class FeatureRef(BaseModel):
    key: str = Id
    label: str = Field(min_length=1, max_length=300)


class ApprovedResponse(BaseModel):
    id: str = Id
    q: str = Field(min_length=1, max_length=2000)
    response: str = Field("", max_length=8000)


class DraftSnapshotIn(BaseModel):
    """What the draft says, to compare the uploaded file with. `price` only for roles that may see it."""

    price: int | None = Field(None, ge=0)
    weeks: int | None = Field(None, ge=0)
    core_features: list[FeatureRef] = Field(default_factory=list, max_length=200)
    standard_features: list[str] = Field(default_factory=list, max_length=200)
    responses: list[ApprovedResponse] = Field(default_factory=list, max_length=200)
    responses_closed: int = Field(0, ge=0)
    responses_total: int = Field(0, ge=0)
    attachments: list[str] = Field(default_factory=list, max_length=100)


class FinalCheckRequest(BaseModel):
    draft: DraftSnapshotIn


class FindingOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    area: Literal["Scope", "Cost", "Timeline", "Responses", "Attachments"]
    ok: bool
    text: str
    from_: int | None = Field(None, alias="from", description="The draft's figure.")
    to: int | None = Field(None, description="The figure in the file.")


class FinalCheckResponse(BaseModel):
    files: list[str]
    checked: bool
    price: int | None = Field(description="Price in the file; null without can_see_restricted.")
    weeks: int | None
    draft_price: int | None
    draft_weeks: int | None
    findings: list[FindingOut] = Field(description="Exactly Scope, Cost, Timeline, Responses, Attachments.")
    meta: Meta


def _unique(values: list[str], what: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"Each {what} must be unique.")


# ---- Write sections (Section Writer Agent) -------------------------------------------


class SectionToWrite(BaseModel):
    key: str = Id
    title: str = Field(min_length=1, max_length=200)
    guidance: str = Field("", max_length=2000, description="How the template says to write it.")


class ClarificationFact(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field("", max_length=2000)


class ExperienceFact(BaseModel):
    client: str = Field(max_length=200)
    title: str = Field(max_length=300)
    year: int = Field(ge=1990, le=2100)
    outcome: str = Field("", max_length=1000)


class ModuleEffortFact(BaseModel):
    label: str = Field(max_length=300)
    person_days: int = Field(ge=0, le=100_000)


class ProposalFacts(BaseModel):
    """Everything the writer may say. A fact left empty is written as "[to be completed]". The effort, team
    and timeline figures are the proposal's own tables: the writer quotes them, never works out its own."""

    client: str = Field("", max_length=200)
    title: str = Field("", max_length=300)
    summary: str = Field("", max_length=4000)
    industry: str = Field("", max_length=100)
    engagement_model: str = Field("", max_length=60)
    delivery_approach: str = Field("", max_length=2000)
    requirements: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=200)
    standard_features: list[Annotated[str, Field(max_length=300)]] = Field(
        default_factory=list, max_length=200
    )
    modules: list[Annotated[str, Field(max_length=300)]] = Field(default_factory=list, max_length=100)
    timeline_weeks: int | None = Field(None, ge=0, le=520)
    team_size: int | None = Field(None, ge=0, le=1000)
    total_person_days: int | None = Field(None, ge=0, le=1_000_000)
    effort_by_module: list[ModuleEffortFact] = Field(default_factory=list, max_length=100)
    assumptions: list[Annotated[str, Field(max_length=1000)]] = Field(default_factory=list, max_length=100)
    clarifications: list[ClarificationFact] = Field(default_factory=list, max_length=100)
    experience: list[ExperienceFact] = Field(default_factory=list, max_length=20)


class WriteSectionsRequest(BaseModel):
    sections: list[SectionToWrite] = Field(min_length=1, max_length=30)
    facts: ProposalFacts

    @model_validator(mode="after")
    def _keys_are_unique(self) -> "WriteSectionsRequest":
        _unique([s.key for s in self.sections], "section key")
        return self


class WrittenSectionOut(BaseModel):
    key: str
    paragraphs: list[str] = Field(description="1 to 5 plain-text paragraphs, each at most 1200 characters.")


class WriteSectionsResponse(BaseModel):
    sections: list[WrittenSectionOut] = Field(description="One per requested section, in the same order.")
    dropped: list[str] = Field(description="Paragraphs removed by the checks (e.g. a money amount).")
    meta: Meta


# ---- Assume answers (Assumption Agent) -----------------------------------------------


class OpenQuestion(BaseModel):
    id: str = Id
    question: str = Field(min_length=1, max_length=2000)
    category: str = Field("", max_length=40)
    why: str = Field("", max_length=1000)


class AssumeAnswersRequest(BaseModel):
    rfp_summary: str = Field("", max_length=4000)
    engagement_model: str = Field("", max_length=60)
    requirements: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=200)
    questions: list[OpenQuestion] = Field(min_length=1, max_length=60)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> "AssumeAnswersRequest":
        _unique([q.id for q in self.questions], "question id")
        return self


class AssumptionOut(BaseModel):
    id: str
    assumption: str = Field(description="What we estimate on, stated as a fact (at most 400 characters).")
    risk: str = Field(description="What changes if the assumption is wrong (at most 300 characters).")


class AssumeAnswersResponse(BaseModel):
    assumptions: list[AssumptionOut] = Field(description="Exactly one per question, in the same order.")
    meta: Meta


# ---- Check an answer (Answer Check Agent) --------------------------------------------


class CheckAnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    why: str = Field("", max_length=1000)
    category: str = Field("", max_length=40)
    answer: str = Field("", max_length=4000)


class CheckAnswerResponse(BaseModel):
    acceptable: bool
    reason: str = Field(description="One sentence for the user when not acceptable; empty when acceptable.")
    suggestion: str = Field(description="A short example of a good answer.")
    meta: Meta


# ---- Size requirements (Sizing Agent) ------------------------------------------------


class RequirementToSize(BaseModel):
    key: str = Id
    label: str = Field(min_length=1, max_length=300)
    detail: str = Field("", max_length=2000)


class SizeRequirementsRequest(BaseModel):
    industry: str = Field("", max_length=100)
    requirements: list[RequirementToSize] = Field(min_length=1, max_length=80)

    @model_validator(mode="after")
    def _keys_are_unique(self) -> "SizeRequirementsRequest":
        _unique([r.key for r in self.requirements], "requirement key")
        return self


class SizeOut(BaseModel):
    key: str
    size: SizeClass
    days: int = Field(description="Build person-days for the size class (set by code, not the model).")
    rationale: str


class SizeRequirementsResponse(BaseModel):
    sizes: list[SizeOut] = Field(description="Exactly one per requirement, in the same order.")
    meta: Meta


# ---- Ask AI about the estimate (Estimate Assistant Agent) ---------------------------


class DeliveryApproachIn(BaseModel):
    key: str = Id
    label: str = Field(min_length=1, max_length=100)
    note: str = Field("", max_length=300)


class ScopeItem(BaseModel):
    key: str = Id
    label: str = Field(min_length=1, max_length=300)
    kind: Literal["core", "custom", "standard"]
    days: int = Field(ge=0, le=100_000)
    must: bool = False


class EstimateState(BaseModel):
    """The estimate as it stands, without any price: the price is never sent to the AI."""

    engagement_model: str = Field("", max_length=100)
    delivery_approach: str = Id
    delivery_approaches: list[DeliveryApproachIn] = Field(default_factory=list, max_length=10)
    weeks: int = Field(ge=1, le=520)
    team: int = Field(ge=1, le=200)
    person_days: int = Field(ge=0, le=1_000_000)
    team_min: int = Field(ge=1, le=200)
    team_max: int = Field(ge=1, le=200)
    weeks_min: int = Field(ge=1, le=520)
    weeks_max: int = Field(ge=1, le=520)
    in_scope: list[ScopeItem] = Field(default_factory=list, max_length=120)
    out_of_scope: list[ScopeItem] = Field(default_factory=list, max_length=120)
    price_set: bool = Field(False, description="Commercial set the price (no amount is ever sent).")
    team_set: bool = Field(False, description="The team size was set, not the standard one.")
    can_change_price: bool = Field(False, description="This person may change the price.")

    @model_validator(mode="after")
    def _consistent(self) -> "EstimateState":
        if self.team_min > self.team_max or self.weeks_min > self.weeks_max:
            raise ValueError("team_min/weeks_min must not be above team_max/weeks_max.")
        _unique([i.key for i in self.in_scope + self.out_of_scope], "scope item key")
        return self


AmountRef = Annotated[str, Field(pattern=r"^AMOUNT_\d{1,2}$")]


class EstimateRequestRequest(BaseModel):
    ask: str = Field(
        min_length=1,
        max_length=500,
        description="The person's words; the backend replaces money amounts by [AMOUNT_1], [AMOUNT_2]...",
    )
    amounts: list[AmountRef] = Field(default_factory=list, max_length=5)
    state: EstimateState


class EstimateActionOut(BaseModel):
    kind: EstimateActionKind
    key: str | None = Field(None, description="leave_out / add_back: a scope item; else an approach key.")
    weeks: int | None = Field(None, description="set_timeline: the target weeks.")
    team: int | None = Field(None, description="set_team: the team size.")
    amount_ref: str | None = Field(None, description="set_price: one of `amounts`, e.g. AMOUNT_1.")
    percent: float | None = Field(None, description="set_price: change against the current price, e.g. -20.")


class EstimateRequestResponse(BaseModel):
    understood: bool = Field(description="False: not about this estimate, or unclear; no actions then.")
    message: str = Field(description="The reply to the person, plain text, never a money amount.")
    actions: list[EstimateActionOut] = Field(description="Only actions the estimate allows, for the backend.")
    meta: Meta


# ---- Write a case study (Case Study Writer Agent) ------------------------------------


class CaseStudyFacts(BaseModel):
    """What the writer may say about the proposal. Never its price."""

    client: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    industry: str = Field("", max_length=100)
    engagement_model: str = Field("", max_length=100)
    outcome: Literal["won", "lost"]
    reason: str = Field("", max_length=500, description="Why we won, or the lesson from the loss.")
    weeks: int | None = Field(None, ge=0, le=520)
    features: list[Annotated[str, Field(max_length=300)]] = Field(default_factory=list, max_length=40)


class CaseStudyTemplateSection(BaseModel):
    key: str = Id
    title: str = Field(min_length=1, max_length=200)
    guidance: str = Field("", max_length=2000)


class WriteCaseStudyRequest(BaseModel):
    entry_id: str = Field(
        min_length=1, max_length=64, description="The library entry; its indexed passages are read if any."
    )
    facts: CaseStudyFacts
    template: list[CaseStudyTemplateSection] = Field(default_factory=list, max_length=30)


class CaseStudyMetricOut(BaseModel):
    v: str = Field(description="The number, e.g. 40%; only numbers written in the facts or the proposal.")
    l: str = Field(description="What it measures.")  # noqa: E741  # the backend's field names


class CaseStudyCardOut(BaseModel):
    title: str
    text: str = ""


class CaseStudyPillarOut(CaseStudyCardOut):
    tag: str = ""


class CaseStudySectionOut(BaseModel):
    key: str = Field(description="The template section's key, as sent.")
    paragraphs: list[str] = Field(description="Plain-text paragraphs, following the section's guidance.")
    bullets: list[str] = Field(
        default_factory=list, description="List items, when the section's guidance shows or asks for a list."
    )


class CaseStudySourceOut(BaseModel):
    passage_id: str
    page: int | None


class WriteCaseStudyResponse(BaseModel):
    title: str
    summary: str
    metrics: list[CaseStudyMetricOut]
    industry: str
    scope: str
    engagement: str
    about_client: str
    challenges: list[CaseStudyCardOut]
    solution_intro: str
    solution_pillars: list[CaseStudyPillarOut]
    features: list[str]
    why_us: str
    sections: list[CaseStudySectionOut] = Field(
        default_factory=list, description="Each template section written, in the template's order."
    )
    sources: list[CaseStudySourceOut] = Field(description="The proposal's passages the story came from.")
    dropped: list[str] = Field(description="What the checks removed (a money amount, an invented metric).")
    meta: Meta


# ---- Outreach email drafting -------------------------------------------------------


class OutreachReference(BaseModel):
    client: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    year: int = Field(ge=1900, le=2200)
    outcome: str = Field("", max_length=500)
    shared: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=10)


class OutreachEmailDraftRequest(BaseModel):
    recipient_name: str = Field(min_length=1, max_length=200)
    recipient_title: str = Field("", max_length=200)
    company: str = Field(min_length=1, max_length=200)
    industry: str = Field("", max_length=120)
    notes: str = Field("", max_length=1000, description="Untrusted context supplied by the writer.")
    known: list[Annotated[str, Field(max_length=300)]] = Field(default_factory=list, max_length=20)
    priorities: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=6)
    signals: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=6)
    goal: Literal["call", "share", "event"]
    tone: Literal["Consultative", "Direct", "Warm"]
    length: Literal["short", "medium", "long"]
    variant: Literal["A", "B", "C"]
    sender_name: str = Field("", max_length=200)
    references: list[OutreachReference] = Field(default_factory=list, max_length=5)
    regenerate: bool = Field(
        False,
        description="A new draft of the same brief: the saved one is not returned; the new one replaces it.",
    )


class OutreachEmailDraftResponse(BaseModel):
    subject: str = Field(min_length=1, max_length=180)
    body: str = Field(min_length=1, max_length=5000, description="Plain text with {{cN}} source markers.")
    cited_references: list[Annotated[int, Field(ge=1, le=5)]] = Field(default_factory=list, max_length=5)
    meta: Meta


# ---- Outreach company research -----------------------------------------------------


class ResearchFact(BaseModel):
    value: str = Field(
        min_length=1, max_length=300, description="What was found, or 'unknown' when no source says."
    )
    source_url: str | None = Field(
        None, max_length=500, description="The page the fact came from; empty only when the value is unknown."
    )


class CompanyProfile(BaseModel):
    """What the web says about a company. Every field names its source; what is not found is 'unknown'."""

    company_name: ResearchFact
    industry: ResearchFact
    size: ResearchFact = Field(description="Staff count or range, as the source states it.")
    location: ResearchFact = Field(description="Headquarters: city and country.")
    priorities: list[ResearchFact] = Field(default_factory=list, max_length=6)
    signals: list[ResearchFact] = Field(
        default_factory=list, max_length=6, description="Recent public events: news, launches, hires."
    )


class CompanyResearchRequest(BaseModel):
    """Only the company and its website: nothing about the person, the notes or our own history is sent, so
    nothing internal can reach a search query."""

    company: str = Field(min_length=1, max_length=200)
    website: str = Field(min_length=1, max_length=300)


class CompanyResearchResponse(CompanyProfile):
    meta: Meta


# ---- Try a provider's model (provider probe) ---------------------------------------


class ProviderProbeRequest(BaseModel):
    """A model to try before it is saved: its settings and, when it needs one, its key. The key is used for
    this request only; it is never stored or logged."""

    api_mode: Literal["responses", "chat_completions"]
    base_url: str | None = Field(None, max_length=2000, description="None: OpenAI itself.")
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = Field(None, description="None for a server that needs no key.")


class ProbeCheck(BaseModel):
    key: Literal["answer", "speed", "tools"]
    status: Literal["pass", "warn", "fail"]
    message: str = Field(description="In plain words: what was tried, or why it failed.")


class ProviderProbeResponse(BaseModel):
    verdict: Literal["ready", "limited", "unsuitable"] = Field(
        description="`unsuitable` when any check failed, `limited` when only warnings, else `ready`."
    )
    checks: list[ProbeCheck]
    seconds: float = Field(description="How long the first (answer) call took.")


# ---- Ask AI about the workspace (Workspace Assistant Agent) --------------------------------


class AskTurn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    answer: str = Field(max_length=4000)


class AskFact(BaseModel):
    """A figure or list the backend counted from the workspace. Never a money value."""

    id: str = Field(pattern=r"^F\d{1,3}$", description="F1, F2...: what the answer cites.")
    label: str = Field(min_length=1, max_length=200, description="What it is, e.g. 'Bid pipeline: outcomes'.")
    text: str = Field(min_length=1, max_length=6000)


class AskDocument(BaseModel):
    """A passage of a document that matches the question."""

    id: str = Field(pattern=r"^D\d{1,3}$", description="D1, D2...: what the answer cites.")
    kind: Literal["proposal", "casestudy", "other"]
    title: str = Field(min_length=1, max_length=300)
    client: str = Field("", max_length=200)
    passage: str = Field("", max_length=3000)


class WorkspaceAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[AskTurn] = Field(default_factory=list, max_length=6, description="Oldest first.")
    facts: list[AskFact] = Field(default_factory=list, max_length=40)
    documents: list[AskDocument] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> "WorkspaceAskRequest":
        ids = [f.id for f in self.facts] + [d.id for d in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("fact and document ids must be unique")
        return self


class WorkspaceAskResponse(BaseModel):
    kind: Literal["data", "general", "chat"] = Field(
        description="data: about the workspace, from the facts and passages; general: general knowledge or "
        "how-to; chat: small talk."
    )
    answered: bool = Field(description="False: the facts and documents do not hold the answer.")
    answer: str = Field(description="Plain text to the person; never a money amount.")
    how: str = Field(description="How the answer was reached: the data used and what was looked at.")
    source_ids: list[str] = Field(
        description="The facts (F…) and documents (D…) it relies on, most important first."
    )
    follow_ups: list[str] = Field(description="Up to 3 follow-up questions.")
    verified: bool = Field(description="False: a figure in the answer could not be traced to the facts.")
    meta: Meta
