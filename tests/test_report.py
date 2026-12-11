import json

from click.testing import CliRunner

from northstar_rag.cli import cli
from northstar_rag.evaluation import EvalRow, EvalSummary
from northstar_rag.report import render_report, results_payload

ROW = EvalRow(
    id="q01",
    question="How do I fix the billing address?",
    expected_sources=["invoice-corrections"],
    should_abstain=False,
    retrieved_docs=["invoice-corrections", "billing-refunds", "invoice-corrections"],
    first_relevant_rank=1,
    top_dense=0.61,
    top_bm25=8.2,
    status="answered",
    abstention_reason=None,
    answer="Send the corrected address. [invoice-corrections]",
    citations=["invoice-corrections"],
    safety_events=[],
    recall=1.0,
    rr=1.0,
    relevance=1.0,
    citation_correct=True,
    faithful=True,
    faithfulness_method="literal",
    decision_correct=True,
)
SUMMARY = EvalSummary(
    mode="extractive",
    n_cases=1,
    recall_at_k=1.0,
    mrr=1.0,
    answer_relevance=1.0,
    citation_correctness=1.0,
    faithfulness=1.0,
    decision_accuracy=1.0,
    rows=[ROW],
)
ABLATION = {m: {"recall_at_k": 1.0, "mrr": 1.0} for m in ("dense", "bm25", "hybrid")}
CALIBRATION = {
    "cases_file": "data/evaluation/calibration.json",
    "selected": {"min_dense": 0.35, "min_bm25": 0.0, "errors": 0},
    "rows": [
        {"min_dense": 0.3, "min_bm25": 0.0, "false_answers": 1, "false_abstentions": 0},
        {"min_dense": 0.35, "min_bm25": 0.0, "false_answers": 0, "false_abstentions": 0},
    ],
}
CONFIG = {"embedding_model": "test-model", "freeze_commit": "abc1234", "top_k": 3}


def test_report_contains_required_sections():
    report = render_report(
        SUMMARY, ABLATION, ABLATION, CALIBRATION, CONFIG, "MY HAND-WRITTEN ANALYSIS"
    )

    for needed in (
        "recall@",
        "MRR",
        "Answer relevance",
        "Faithfulness",
        "Decision accuracy",
        "| q01 |",
        "Threshold decision",
        "dense",
        "bm25",
        "hybrid",
        "abc1234",
        "MY HAND-WRITTEN ANALYSIS",
    ):
        assert needed in report, needed


def test_results_payload_is_json_serializable():
    payload = results_payload(SUMMARY, ABLATION, CONFIG)

    assert set(payload) == {"config", "metrics", "ablation", "generated_at", "n_cases"}
    assert json.loads(json.dumps(payload))["metrics"]["decision_accuracy"] == 1.0


def test_evaluate_smoke_writes_report(tmp_path):
    out = tmp_path / "report.md"
    result = CliRunner().invoke(
        cli,
        [
            "evaluate",
            "--smoke",
            "--cases",
            "data/evaluation/calibration.json",
            "--output",
            str(out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "| cal01 |" in out.read_text(encoding="utf-8")


def _official_report_bytes():
    from northstar_rag.config import Settings

    return (Settings.from_env().reports_dir / "evaluation_report.md").read_bytes()


def test_smoke_evaluate_cannot_overwrite_official_report():
    before = _official_report_bytes()
    for args in (
        ["evaluate", "--smoke", "--cases", "data/evaluation/calibration.json"],
        ["evaluate", "--smoke", "--output", "reports/evaluation_report.md"],
    ):
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 2, result.output
        assert "--output" in result.output

    assert _official_report_bytes() == before
