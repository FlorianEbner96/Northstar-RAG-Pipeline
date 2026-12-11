import dataclasses
from pathlib import Path

from click.testing import CliRunner

from northstar_rag.calibration import CalibrationRow, load_cases, run_grid, select
from northstar_rag.cli import cli
from northstar_rag.config import Settings
from northstar_rag.encoders import HashDenseEncoder
from northstar_rag.generation import ExtractiveGenerator
from northstar_rag.models import EvalCase
from northstar_rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]


def _row(dense, bm25, false_answers, false_abstentions):
    return CalibrationRow(
        min_dense=dense,
        min_bm25=bm25,
        false_answers=false_answers,
        false_abstentions=false_abstentions,
    )


def test_load_cases_reads_calibration_set():
    cases = load_cases(ROOT / "data" / "evaluation" / "calibration.json")

    assert [c.id for c in cases] == ["cal01", "cal02", "cal03", "cal04", "cal05", "cal06"]
    assert sum(c.should_abstain for c in cases) == 3


def test_errors_weight_false_answers_double():
    assert _row(0.3, 0.0, 1, 0).errors == 2
    assert _row(0.3, 0.0, 0, 1).errors == 1


def test_select_prefers_fewer_false_answers():
    confident_wrong = _row(0.30, 0.0, false_answers=1, false_abstentions=0)
    too_careful = _row(0.40, 0.0, false_answers=0, false_abstentions=1)

    assert select([confident_wrong, too_careful]) == too_careful


def test_select_tie_breaks_to_middle_dense_then_smallest_bm25():
    rows = [
        _row(0.30, 0.0, 0, 0),
        _row(0.35, 0.5, 0, 0),
        _row(0.35, 0.0, 0, 0),
        _row(0.40, 0.0, 0, 0),
        _row(0.25, 0.0, 1, 0),  # worse, must be ignored
    ]

    chosen = select(rows)

    assert (chosen.min_dense, chosen.min_bm25) == (0.35, 0.0)


def test_run_grid_counts_decisions():
    settings = dataclasses.replace(Settings.from_env(), groq_api_key="")
    pipeline = RAGPipeline(settings, dense=HashDenseEncoder(), generator=ExtractiveGenerator())
    cases = [
        EvalCase(
            id="s",
            question="How do I report an unexpected absence?",
            expected_sources=["programme-attendance"],
            required_terms=[],
            should_abstain=False,
        ),
        EvalCase(
            id="u",
            question="Where can I find the cafeteria menu?",
            expected_sources=[],
            required_terms=[],
            should_abstain=True,
        ),
    ]

    permissive, strict = run_grid(pipeline, cases, dense_grid=[0.0, 1.0], bm25_grid=[0.0])
    pipeline.close()

    assert (permissive.false_answers, permissive.false_abstentions) == (0, 0)
    assert (strict.false_answers, strict.false_abstentions) == (0, 1)  # 1.0 rejects everything


def test_calibrate_refuses_final_question_set():
    result = CliRunner().invoke(
        cli, ["calibrate", "--smoke", "--cases", "data/evaluation/questions.json"]
    )

    assert result.exit_code == 2
    assert "questions.json" in result.output


def test_select_ignores_stray_strict_bm25_cells():
    # Shape of the real MiniLM grid: error-free for dense 0.30-0.45 at every bm25 floor,
    # plus two stray cells where a strict bm25 floor compensates for a loose dense floor.
    rows = [_row(d, b, 0, 0) for d in (0.30, 0.35, 0.40, 0.45) for b in (0.0, 3.0)]
    rows += [_row(0.20, 3.0, 0, 0), _row(0.25, 3.0, 0, 0)]
    rows += [_row(0.20, 0.0, 1, 0), _row(0.50, 0.0, 0, 1)]

    chosen = select(rows)

    assert (chosen.min_dense, chosen.min_bm25) == (0.35, 0.0)
