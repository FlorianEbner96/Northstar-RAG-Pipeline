import pytest

from northstar_rag.config import Settings


def test_defaults_are_relative_to_root(tmp_path):
    settings = Settings.from_env(tmp_path)

    assert settings.data_dir == tmp_path / "data" / "knowledge_base"
    assert settings.reports_dir == tmp_path / "reports"
    assert settings.calibration_file == tmp_path / "data" / "evaluation" / "calibration.json"
    assert settings.questions_file == tmp_path / "data" / "evaluation" / "questions.json"
    assert settings.qdrant_url is None
    assert settings.storage_path is None


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("TOP_K", "5")
    monkeypatch.setenv("MIN_DENSE_SCORE", "0.4")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("VECTOR_STORAGE_PATH", "storage/qdrant")

    settings = Settings.from_env(tmp_path)

    assert settings.top_k == 5
    assert settings.min_dense_score == 0.4
    assert settings.qdrant_url == "http://qdrant:6333"
    assert settings.storage_path == tmp_path / "storage" / "qdrant"


@pytest.mark.parametrize(("name", "value"), [("TOP_K", "0"), ("MIN_DENSE_SCORE", "1.5")])
def test_invalid_values_rejected(monkeypatch, tmp_path, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        Settings.from_env(tmp_path)


def test_key_not_in_repr(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")

    settings = Settings.from_env(tmp_path)

    assert settings.groq_api_key == "secret-value"
    assert "secret-value" not in repr(settings)


def test_frozen_gate_thresholds(tmp_path):
    # Chosen on calibration.json (reports/calibration.json); changing them requires
    # re-running calibration, never tuning on questions.json.
    settings = Settings.from_env(tmp_path)

    assert (settings.min_dense_score, settings.min_bm25_score) == (0.35, 0.0)
