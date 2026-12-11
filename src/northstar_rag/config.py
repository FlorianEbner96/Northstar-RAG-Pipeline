"""Settings loaded from the environment.

Every path is derived from PROJECT_ROOT or an env var, never hard-coded, so the
same code runs from a Windows checkout and inside a Linux container
(NORTHSTAR_ROOT=/app) without path translation.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = (
    Path(os.environ["NORTHSTAR_ROOT"])
    if os.environ.get("NORTHSTAR_ROOT")
    else Path(__file__).resolve().parents[2]
)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


@dataclass(frozen=True)
class Settings:
    """All configurable inputs of the pipeline."""

    project_root: Path
    data_dir: Path
    calibration_file: Path
    questions_file: Path
    reports_dir: Path
    qdrant_url: str | None
    storage_path: Path | None
    embedding_model: str
    embedding_revision: str | None
    groq_api_key: str = field(repr=False)
    groq_model: str
    top_k: int = 3
    candidate_k: int = 25
    rrf_k: int = 60
    # Frozen gate thresholds, selected on calibration.json (see reports/calibration.json).
    min_dense_score: float = 0.35
    min_bm25_score: float = 0.0

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.candidate_k < self.top_k or self.rrf_k < 1:
            raise ValueError("Use TOP_K >= 1, CANDIDATE_K >= TOP_K and RRF_K >= 1.")
        if not (math.isfinite(self.min_dense_score) and 0 <= self.min_dense_score <= 1):
            raise ValueError("MIN_DENSE_SCORE must be between 0 and 1.")
        if not (math.isfinite(self.min_bm25_score) and self.min_bm25_score >= 0):
            raise ValueError("MIN_BM25_SCORE must be a finite number >= 0.")

    @classmethod
    def from_env(cls, root: Path | None = None) -> "Settings":
        """Read `<root>/.env` (without overriding real env vars) and build settings."""

        root = (root or PROJECT_ROOT).resolve()
        load_dotenv(root / ".env", override=False)

        def env(name: str) -> str:
            return os.getenv(name, "").strip()

        storage = env("VECTOR_STORAGE_PATH")
        model = env("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        revision = env("EMBEDDING_REVISION") or (
            DEFAULT_EMBEDDING_REVISION if model == DEFAULT_EMBEDDING_MODEL else None
        )
        return cls(
            project_root=root,
            data_dir=root / "data" / "knowledge_base",
            calibration_file=root / "data" / "evaluation" / "calibration.json",
            questions_file=root / "data" / "evaluation" / "questions.json",
            reports_dir=root / "reports",
            qdrant_url=env("QDRANT_URL") or None,
            storage_path=root / storage if storage else None,
            embedding_model=model,
            embedding_revision=revision,
            groq_api_key=env("GROQ_API_KEY"),
            groq_model=env("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
            top_k=int(env("TOP_K") or 3),
            candidate_k=int(env("CANDIDATE_K") or 25),
            rrf_k=int(env("RRF_K") or 60),
            min_dense_score=float(env("MIN_DENSE_SCORE") or 0.35),
            min_bm25_score=float(env("MIN_BM25_SCORE") or 0.0),
        )
