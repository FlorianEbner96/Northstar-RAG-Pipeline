"""The end-to-end pipeline: one `answer()` used by the CLI, the evaluation and the API.

Order of checks for every question:
1. empty question            -> abstained (empty_question)
2. injection in the question -> blocked_input (no retrieval)
3. retrieve + safety filter + evidence gate; nothing accepted -> abstained (no_accepted_evidence)
4. generate from accepted evidence only; "I don't know" -> abstained (generator_fallback)
5. answer leaks prompt / carries injection text -> blocked_output
6. citations not all from accepted evidence -> invalid_citations
7. otherwise -> answered
"""

import time

from .config import Settings
from .encoders import DenseEncoder, SentenceTransformerEncoder
from .generation import (
    FALLBACK_TEXT,
    SYSTEM_PROMPT,
    ExtractiveGenerator,
    Generator,
    GroqGenerator,
    citations_in,
    is_fallback,
    validate_citations,
)
from .indexing import build_index
from .models import Answer, Hit, Status, Trace
from .retrieval import Retriever
from .safety import is_injection, output_is_unsafe

BLOCKED_INPUT_TEXT = "Request blocked by input safety policy."
BLOCKED_OUTPUT_TEXT = "Answer withheld by output safety policy."


def default_generator(settings: Settings) -> Generator:
    """Live Groq answers only when a key is configured; otherwise deterministic extraction."""

    if settings.groq_api_key:
        return GroqGenerator(settings.groq_api_key, settings.groq_model)
    return ExtractiveGenerator()


class RAGPipeline:
    """Builds the index once, then answers questions."""

    def __init__(
        self,
        settings: Settings,
        dense: DenseEncoder | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings
        self.dense = dense or SentenceTransformerEncoder(
            settings.embedding_model, settings.embedding_revision
        )
        self.generator = generator or default_generator(settings)
        self.store, self.chunks, self.sparse = build_index(settings, self.dense)
        self.retriever = Retriever(self.store, self.dense, self.sparse, settings)

    def close(self) -> None:
        self.store.close()

    def answer(
        self,
        question: str,
        *,
        min_dense_score: float | None = None,
        min_bm25_score: float | None = None,
    ) -> Answer:
        """Answer, abstain or block, always with a trace that explains why."""

        start = time.perf_counter()
        s = self.settings
        min_dense = s.min_dense_score if min_dense_score is None else min_dense_score
        min_bm25 = s.min_bm25_score if min_bm25_score is None else min_bm25_score
        hits: list[Hit] = []
        events: list[str] = []

        def result(
            status: Status, text: str, reason: str | None = None, citations: list[str] | None = None
        ) -> Answer:
            trace = Trace(
                hits=hits,
                safety_events=events,
                top_k=s.top_k,
                min_dense_score=min_dense,
                min_bm25_score=min_bm25,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
            return Answer(
                question=question,
                answer=text,
                status=status,
                abstention_reason=reason,
                citations=citations or [],
                mode=self.generator.mode,
                trace=trace,
            )

        if not question.strip():
            return result("abstained", FALLBACK_TEXT, "empty_question")
        if is_injection(question):
            events.append("blocked_user_instruction")
            return result("blocked_input", BLOCKED_INPUT_TEXT)

        hits, retrieval_events = self.retriever.retrieve(
            question, min_dense_score=min_dense, min_bm25_score=min_bm25
        )
        events.extend(retrieval_events)
        accepted = [h for h in hits if h.accepted]
        if not accepted:
            return result("abstained", FALLBACK_TEXT, "no_accepted_evidence")

        text = self.generator.generate(question, accepted)
        if is_fallback(text):
            return result("abstained", FALLBACK_TEXT, "generator_fallback")
        if output_is_unsafe(text, SYSTEM_PROMPT):
            events.append("blocked_unsafe_output")
            return result("blocked_output", BLOCKED_OUTPUT_TEXT)
        if not validate_citations(text, {h.document_id for h in accepted}):
            events.append("invalid_citations_rejected")
            return result("invalid_citations", FALLBACK_TEXT)
        return result("answered", text, citations=citations_in(text))
