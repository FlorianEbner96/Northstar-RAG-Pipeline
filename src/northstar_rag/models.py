"""Typed records shared by ingestion, retrieval, generation, evaluation and the API."""

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["answered", "abstained", "blocked_input", "invalid_citations", "blocked_output"]


class Chunk(BaseModel):
    """One independently retrievable passage with its citation metadata."""

    chunk_id: str
    document_id: str
    title: str
    section: str | None = None
    position: int
    text: str
    word_count: int
    source_path: str
    content_sha256: str


class Hit(Chunk):
    """A retrieved chunk with the evidence from both retrieval legs."""

    rrf_score: float = 0.0
    dense_score: float = 0.0
    dense_rank: int | None = None
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    accepted: bool = False


class Trace(BaseModel):
    """Everything needed to explain one answer."""

    hits: list[Hit] = Field(default_factory=list)
    safety_events: list[str] = Field(default_factory=list)
    top_k: int
    min_dense_score: float
    min_bm25_score: float
    latency_ms: float = 0.0


class Answer(BaseModel):
    """The answer contract shared by CLI, evaluation and API."""

    question: str
    answer: str
    status: Status
    abstention_reason: str | None = None
    citations: list[str] = Field(default_factory=list)
    mode: str
    trace: Trace | None = None


class EvalCase(BaseModel):
    """One labelled question from the calibration or final set."""

    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool
