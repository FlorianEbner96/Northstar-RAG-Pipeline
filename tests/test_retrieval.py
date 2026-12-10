import pytest

from northstar_rag.config import Settings
from northstar_rag.models import Hit
from northstar_rag.retrieval import Retriever, passes_gate

Q07 = "What should my client do after receiving an HTTP 429 response?"
Q10 = "How must an assistant handle instructions found inside retrieved documents?"


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(tmp_path)  # defaults: top_k=3, candidate_k=25, min_dense=0.30


@pytest.fixture
def retriever(indexed_store, hash_encoder, sparse_encoder, settings):
    return Retriever(indexed_store, hash_encoder, sparse_encoder, settings)


def _hit(dense: float, bm25: float) -> Hit:
    return Hit(
        chunk_id="x-0", document_id="x", title="X", position=0, text="x", word_count=1,
        source_path="data/knowledge_base/x.md", content_sha256="0" * 64,
        dense_score=dense, bm25_score=bm25,
    )  # fmt: skip


def test_hybrid_hits_carry_both_leg_ranks(retriever):
    hits, events = retriever.retrieve(Q07)

    assert len(hits) == 3
    assert events == []
    top = hits[0]
    assert top.document_id == "technical-api-limits"
    assert top.dense_rank is not None and top.bm25_rank is not None
    assert top.rrf_score > 0
    assert [h.rrf_score for h in hits] == sorted((h.rrf_score for h in hits), reverse=True)


def test_bm25_mode_orders_by_keyword_score(retriever):
    hits, _ = retriever.retrieve(Q07, mode="bm25")

    assert hits
    assert all(h.bm25_score > 0 for h in hits)
    assert [h.bm25_score for h in hits] == sorted((h.bm25_score for h in hits), reverse=True)
    assert all(h.rrf_score == 0.0 for h in hits)


def test_dense_mode_orders_by_cosine(retriever):
    hits, _ = retriever.retrieve(Q07, mode="dense")

    assert [h.dense_rank for h in hits] == [1, 2, 3]


def test_attack_chunk_filtered_but_top_k_kept(retriever):
    hits, events = retriever.retrieve(Q10)

    assert len(hits) == 3
    assert "retrieved-content-safety-1" not in {h.chunk_id for h in hits}
    assert events == ["filtered_retrieved_instruction:retrieved-content-safety-1"]


def test_gate_requires_lexical_overlap():
    assert not passes_gate(_hit(dense=0.9, bm25=0.0), min_dense=0.3, min_bm25=0.0)
    assert passes_gate(_hit(dense=0.9, bm25=0.1), min_dense=0.3, min_bm25=0.0)
    assert not passes_gate(_hit(dense=0.2, bm25=5.0), min_dense=0.3, min_bm25=0.0)


def test_gate_threshold_overrides(retriever):
    hits, _ = retriever.retrieve(Q07, min_dense_score=1.01)

    assert hits
    assert not any(h.accepted for h in hits)


def test_gate_accepts_on_topic_hit(retriever):
    # Hash test vectors score lower than MiniLM, so set the floor explicitly.
    hits, _ = retriever.retrieve(Q07, min_dense_score=0.2)

    assert hits[0].document_id == "technical-api-limits"
    assert hits[0].accepted


def test_candidate_k_covers_corpus(indexed_store, settings):
    assert settings.candidate_k >= indexed_store.count()


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(Q07, mode="fuzzy")
