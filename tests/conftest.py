"""Shared test fixtures: isolated environment, offline encoders, real corpus."""

from pathlib import Path

import pytest

from northstar_rag.encoders import BM25SparseEncoder, HashDenseEncoder
from northstar_rag.ingestion import chunk_documents, embed_text, load_documents
from northstar_rag.store import VectorStore

ROOT = Path(__file__).resolve().parents[1]

ENV_VARS = (
    "TOP_K",
    "CANDIDATE_K",
    "RRF_K",
    "MIN_DENSE_SCORE",
    "MIN_BM25_SCORE",
    "QDRANT_URL",
    "VECTOR_STORAGE_PATH",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "EMBEDDING_MODEL",
    "EMBEDDING_REVISION",
    "NORTHSTAR_ROOT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Keep a developer's shell or .env values out of every test."""

    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def corpus_chunks():
    """The real knowledge base, chunked (22 chunks)."""

    return chunk_documents(load_documents(ROOT / "data" / "knowledge_base", ROOT))


@pytest.fixture(scope="session")
def hash_encoder():
    return HashDenseEncoder()


@pytest.fixture(scope="session")
def sparse_encoder(corpus_chunks):
    encoder = BM25SparseEncoder()
    encoder.fit([embed_text(c) for c in corpus_chunks])
    return encoder


@pytest.fixture
def indexed_store(corpus_chunks, hash_encoder, sparse_encoder):
    """In-memory Qdrant holding the real corpus, built with offline encoders."""

    texts = [embed_text(c) for c in corpus_chunks]
    store = VectorStore(hash_encoder.dimension)
    store.replace(corpus_chunks, hash_encoder.encode(texts), sparse_encoder.encode_documents(texts))
    yield store
    store.close()
