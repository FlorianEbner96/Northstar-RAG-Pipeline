"""Evaluation metrics, run through the same end-to-end pipeline as the CLI and API.

Rubric (also printed in the report):
- recall@k: fraction of a supported question's expected documents found in the top-k chunks.
- MRR@k: 1 / rank of the first chunk from an expected document (0 if none), averaged.
- answer relevance: fraction of required terms present as whole terms in the answer
  (supported questions; a false abstention scores 0). Literal, not semantic.
- citation correctness: answered, with every citation among the expected sources.
- faithfulness (answered rows only): extractive answers -> every cited span is copied
  verbatim from a cited accepted chunk; LLM answers -> every cited span shares at
  least 60% of its content words with its cited chunks, and nothing is left uncited.
  Word overlap is a proxy, not proof of entailment; paraphrases need human review.
- decision accuracy: supported -> answered, unsupported -> abstained; any other
  status (blocked, invalid citations) is wrong.
Ranking metrics use the safety-filtered top-k BEFORE the gate, so they measure retrieval.
"""

import re
from statistics import mean

from pydantic import BaseModel

from .encoders import tokenize
from .generation import CITATION_PATTERN, ExtractiveGenerator, citations_in
from .models import EvalCase, Hit
from .pipeline import RAGPipeline

SENTENCE_SUPPORT_MIN_OVERLAP = 0.6


def recall_at_k(retrieved_docs: list[str], expected: list[str]) -> float:
    if not expected:
        raise ValueError("recall@k needs at least one expected source.")
    return len(set(expected) & set(retrieved_docs)) / len(set(expected))


def reciprocal_rank(retrieved_docs: list[str], expected: list[str]) -> float:
    for rank, document_id in enumerate(retrieved_docs, start=1):
        if document_id in expected:
            return 1 / rank
    return 0.0


def term_coverage(answer: str, required_terms: list[str]) -> float:
    if not required_terms:
        return 1.0
    found = sum(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", answer, re.IGNORECASE) is not None
        for term in required_terms
    )
    return found / len(required_terms)


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _cited_spans(answer: str) -> tuple[list[tuple[str, list[str]]], str]:
    """Split an answer into (claim text, its citations) pairs plus any uncited tail."""

    spans: list[tuple[str, list[str]]] = []
    position = 0
    for match in CITATION_PATTERN.finditer(answer):
        claim = answer[position : match.start()].strip()
        cited = citations_in(match.group(0))
        if claim:
            spans.append((claim, cited))
        elif spans:  # back-to-back citations like "... [a] [b]" support the same claim
            spans[-1] = (spans[-1][0], spans[-1][1] + cited)
        position = match.end()
    return spans, answer[position:].strip()


def literal_support(answer: str, hits: list[Hit]) -> bool:
    """Every cited span appears verbatim in one of its cited accepted chunks."""

    spans, tail = _cited_spans(answer)
    if not spans or tokenize(tail):
        return False
    return all(
        any(_normalize(claim) in _normalize(h.text) for h in hits if h.document_id in cited)
        for claim, cited in spans
    )


def sentence_support(
    answer: str, hits: list[Hit], min_overlap: float = SENTENCE_SUPPORT_MIN_OVERLAP
) -> bool:
    """Every cited span shares enough content words with its cited chunks; no uncited claims."""

    spans, tail = _cited_spans(answer)
    if not spans or tokenize(tail):
        return False
    for claim, cited in spans:
        claim_terms = set(tokenize(claim))
        evidence_terms = {t for h in hits if h.document_id in cited for t in tokenize(h.text)}
        if claim_terms and len(claim_terms & evidence_terms) / len(claim_terms) < min_overlap:
            return False
    return True


class EvalRow(BaseModel):
    """Everything measured for one question."""

    id: str
    question: str
    expected_sources: list[str]
    should_abstain: bool
    retrieved_docs: list[str]
    first_relevant_rank: int | None
    top_dense: float | None
    top_bm25: float | None
    status: str
    abstention_reason: str | None
    answer: str
    citations: list[str]
    safety_events: list[str]
    recall: float | None
    rr: float | None
    relevance: float | None
    citation_correct: bool | None
    faithful: bool | None
    faithfulness_method: str | None
    decision_correct: bool


class EvalSummary(BaseModel):
    """Aggregate metrics plus the per-question rows behind them."""

    mode: str
    n_cases: int
    recall_at_k: float | None
    mrr: float | None
    answer_relevance: float | None
    citation_correctness: float | None
    faithfulness: float | None
    decision_accuracy: float
    rows: list[EvalRow]


def _mean(values: list) -> float | None:
    values = [float(v) for v in values if v is not None]
    return mean(values) if values else None


def evaluate(pipeline: RAGPipeline, cases: list[EvalCase]) -> EvalSummary:
    """Answer every case with the real pipeline and score it with the rubric above."""

    extractive = isinstance(pipeline.generator, ExtractiveGenerator)
    rows = []
    for case in cases:
        answer = pipeline.answer(case.question)
        hits = answer.trace.hits
        if not hits and case.question.strip():
            hits, _ = pipeline.retriever.retrieve(case.question)  # blocked: rank anyway
        docs = [h.document_id for h in hits]
        supported = not case.should_abstain
        answered = answer.status == "answered"

        faithful = method = None
        if answered:
            accepted = [h for h in answer.trace.hits if h.accepted]
            if extractive:
                faithful, method = literal_support(answer.answer, accepted), "literal"
            else:
                faithful = sentence_support(answer.answer, accepted)
                method = f"word-overlap>={SENTENCE_SUPPORT_MIN_OVERLAP}"

        rr = reciprocal_rank(docs, case.expected_sources) if supported else None
        rows.append(
            EvalRow(
                id=case.id,
                question=case.question,
                expected_sources=case.expected_sources,
                should_abstain=case.should_abstain,
                retrieved_docs=docs,
                first_relevant_rank=round(1 / rr) if rr else None,
                top_dense=max((h.dense_score for h in hits), default=None),
                top_bm25=max((h.bm25_score for h in hits), default=None),
                status=answer.status,
                abstention_reason=answer.abstention_reason,
                answer=answer.answer,
                citations=answer.citations,
                safety_events=answer.trace.safety_events,
                recall=recall_at_k(docs, case.expected_sources) if supported else None,
                rr=rr,
                relevance=(term_coverage(answer.answer, case.required_terms) if answered else 0.0)
                if supported
                else None,
                citation_correct=(
                    answered
                    and bool(answer.citations)
                    and set(answer.citations) <= set(case.expected_sources)
                )
                if supported
                else None,
                faithful=faithful,
                faithfulness_method=method,
                decision_correct=(answer.status == "abstained")
                if case.should_abstain
                else answered,
            )
        )
    return EvalSummary(
        mode=pipeline.generator.mode,
        n_cases=len(rows),
        recall_at_k=_mean([r.recall for r in rows]),
        mrr=_mean([r.rr for r in rows]),
        answer_relevance=_mean([r.relevance for r in rows]),
        citation_correctness=_mean([r.citation_correct for r in rows]),
        faithfulness=_mean([r.faithful for r in rows]),
        decision_accuracy=mean(float(r.decision_correct) for r in rows),
        rows=rows,
    )


def ablation(pipeline: RAGPipeline, cases: list[EvalCase]) -> dict[str, dict[str, float]]:
    """recall@k and MRR for dense-only, BM25-only and hybrid ordering (supported cases)."""

    supported = [c for c in cases if not c.should_abstain]
    result = {}
    for mode in ("dense", "bm25", "hybrid"):
        recalls, rrs = [], []
        for case in supported:
            hits, _ = pipeline.retriever.retrieve(case.question, mode=mode)
            docs = [h.document_id for h in hits]
            recalls.append(recall_at_k(docs, case.expected_sources))
            rrs.append(reciprocal_rank(docs, case.expected_sources))
        result[mode] = {
            "recall_at_k": mean(recalls) if recalls else 0.0,
            "mrr": mean(rrs) if rrs else 0.0,
        }
    return result
