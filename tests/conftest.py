"""Shared test fixtures."""

import pytest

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
