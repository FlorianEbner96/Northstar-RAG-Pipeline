import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from northstar_rag.api import create_app
from northstar_rag.config import Settings
from northstar_rag.models import Answer, Trace

FIXED = Answer(
    question="How quickly does a password reset link expire?",
    answer="Each reset link expires after 20 minutes. [account-password]",
    status="answered",
    citations=["account-password"],
    mode="extractive",
    trace=Trace(top_k=3, min_dense_score=0.35, min_bm25_score=0.0, latency_ms=5.0),
)


class FakePipeline:
    def __init__(self) -> None:
        self.chunks = [object()] * 21
        self.generator = SimpleNamespace(mode="extractive")
        self.closed = False
        self.questions: list[str] = []

    def answer(self, question: str) -> Answer:
        self.questions.append(question)
        return FIXED.model_copy(update={"question": question})

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def make_client():
    def make(settings: Settings | None = None) -> TestClient:
        return TestClient(create_app(FakePipeline, settings or Settings.from_env()))

    return make


def test_ask_returns_answer_with_trace(make_client):
    with make_client() as client:
        response = client.post("/ask", json={"question": "Reset link expiry?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["question"] == "Reset link expiry?"
    assert body["citations"] == ["account-password"]
    assert body["trace"]["top_k"] == 3


def test_ask_too_long_is_422(make_client):
    with make_client() as client:
        response = client.post("/ask", json={"question": "x" * 2001})

    assert response.status_code == 422


def test_metrics_404_when_missing(make_client, tmp_path):
    settings = replace(Settings.from_env(), reports_dir=tmp_path)
    with make_client(settings) as client:
        response = client.get("/metrics")

    assert response.status_code == 404
    assert response.json() == {"detail": "No evaluation results yet"}


def test_metrics_serves_json(make_client, tmp_path):
    (tmp_path / "evaluation_results.json").write_text(
        json.dumps({"metrics": {"decision_accuracy": 0.938}}), encoding="utf-8"
    )
    settings = replace(Settings.from_env(), reports_dir=tmp_path)
    with make_client(settings) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.json()["metrics"]["decision_accuracy"] == 0.938


def test_health_ok(make_client):
    with make_client() as client:
        body = client.get("/health").json()

    assert body == {"status": "ok", "chunks": 21, "mode": "extractive", "qdrant": "memory"}


def test_root_serves_page(make_client):
    with make_client() as client:
        response = client.get("/")

    assert response.status_code == 200
    assert 'id="question"' in response.text


def test_pipeline_closed_on_shutdown():
    pipeline = FakePipeline()
    with TestClient(create_app(lambda: pipeline, Settings.from_env())):
        pass

    assert pipeline.closed


def test_startup_retries_until_qdrant_is_reachable():
    attempts = []

    def flaky() -> FakePipeline:
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("qdrant not up yet")
        return FakePipeline()

    app = create_app(flaky, Settings.from_env(), retries=5, retry_delay=0)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"

    assert len(attempts) == 3


def test_startup_gives_up_after_retries():
    def down() -> FakePipeline:
        raise ConnectionError("qdrant down")

    with (
        pytest.raises(ConnectionError),
        TestClient(create_app(down, Settings.from_env(), retries=2, retry_delay=0)),
    ):
        pass


def test_page_never_inserts_html(make_client):
    """Answer text is untrusted: the page must only use textContent / DOM nodes."""
    with make_client() as client:
        page = client.get("/").text

    assert ".innerHTML" not in page
    assert ".outerHTML" not in page
    assert "insertAdjacentHTML" not in page
    assert "http://" not in page and "https://" not in page  # no CDNs or external assets
