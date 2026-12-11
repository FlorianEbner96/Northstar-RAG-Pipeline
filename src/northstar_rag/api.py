"""Web service: the page, `/ask`, `/metrics` and `/health`.

Run with `python -m northstar_rag serve`. The pipeline is built once at startup
(index + model load) and shared by every request.
"""

import json
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException

from .config import Settings
from .models import Answer
from .pipeline import RAGPipeline

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 2000
# Errors meaning "Qdrant is not reachable yet" (compose starts both containers together).
CONNECTION_ERRORS = (ConnectionError, httpx.TransportError, ResponseHandlingException)


class AskRequest(BaseModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS)


def _build_with_retry(factory: Callable[[], RAGPipeline], retries: int, delay: float):
    for attempt in range(1, retries + 1):
        try:
            return factory()
        except CONNECTION_ERRORS as error:
            if attempt == retries:
                raise
            log.warning("Qdrant not reachable (%s), retry %d/%d", error, attempt, retries)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def create_app(
    pipeline_factory: Callable[[], RAGPipeline] | None = None,
    settings: Settings | None = None,
    *,
    retries: int = 10,
    retry_delay: float = 3.0,
) -> FastAPI:
    """Build the app. Nothing heavy happens here: the pipeline is built in the lifespan."""

    def get_settings() -> Settings:
        nonlocal settings
        if settings is None:
            settings = Settings.from_env()
        return settings

    def default_factory() -> RAGPipeline:
        return RAGPipeline(get_settings())

    factory = pipeline_factory or default_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = _build_with_retry(factory, retries, retry_delay)
        try:
            yield
        finally:
            app.state.pipeline.close()

    app = FastAPI(title="Northstar support RAG", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/ask")
    def ask(request: AskRequest) -> Answer:
        return app.state.pipeline.answer(request.question)

    @app.get("/metrics")
    def metrics() -> dict:
        results = get_settings().reports_dir / "evaluation_results.json"
        if not results.exists():
            raise HTTPException(status_code=404, detail="No evaluation results yet")
        return json.loads(results.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict:
        pipeline = getattr(app.state, "pipeline", None)
        s = get_settings()
        qdrant = s.qdrant_url or ("local" if s.storage_path else "memory")
        if pipeline is None:
            return {"status": "starting", "chunks": 0, "mode": "", "qdrant": qdrant}
        return {
            "status": "ok",
            "chunks": len(pipeline.chunks),
            "mode": pipeline.generator.mode,
            "qdrant": qdrant,
        }

    return app


app = create_app()
