"""Render the evaluation report (markdown) and the metrics payload the web app serves."""

import inspect
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version

from .evaluation import SENTENCE_SUPPORT_MIN_OVERLAP, EvalSummary
from .ingestion import chunk_documents
from .pipeline import RAGPipeline

METRICS = (
    ("recall_at_k", "recall@3"),
    ("mrr", "MRR@3"),
    ("answer_relevance", "Answer relevance"),
    ("citation_correctness", "Citation correctness"),
    ("faithfulness", "Faithfulness"),
    ("decision_accuracy", "Decision accuracy"),
)

RUBRIC = f"""\
| Metric | Rubric | Scored on |
|---|---|---|
| recall@3 | Share of the expected source documents found in the top 3 retrieved chunks (before the gate) | answerable cases |
| MRR@3 | 1 / rank of the first chunk from an expected document (0 if none in the top 3) | answerable cases |
| Answer relevance | Share of the case's `required_terms` that appear as whole terms in the answer; a wrong abstention scores 0 | answerable cases |
| Citation correctness | Answered, at least one citation, and every citation is an expected source | answerable cases |
| Faithfulness | Every cited span is supported by a chunk it cites, and nothing is left uncited. Extractive: the span is a **verbatim** copy (literal support). LLM: at least {SENTENCE_SUPPORT_MIN_OVERLAP:.0%} of the span's content words occur in the cited chunk (a proxy; it cannot see negation flips) | answered cases |
| Decision accuracy | Answered when `should_abstain` is false, abstained when it is true; a blocked answer counts as wrong for an answerable case | all cases |
"""


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def freeze_commit(settings) -> str:
    """The commit that froze the gate thresholds (last change to calibration.json)."""

    try:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%h", "--", "reports/calibration.json"],
            cwd=settings.project_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def report_config(pipeline: RAGPipeline) -> dict:
    """The version record: everything needed to reproduce the numbers."""

    s = pipeline.settings
    chunk_defaults = inspect.signature(chunk_documents).parameters
    config = {
        "embedding_model": pipeline.dense.name,
        "embedding_revision": s.embedding_revision,
        "sentence_transformers": version("sentence-transformers"),
        "qdrant_client": version("qdrant-client"),
        "collection": pipeline.store.collection_info(),
        "chunking": (
            "one paragraph per chunk (## headings set the section); paragraphs over "
            f"{chunk_defaults['max_words'].default} words split into windows with "
            f"{chunk_defaults['overlap_words'].default} words overlap"
        ),
        "top_k": s.top_k,
        "candidate_k": s.candidate_k,
        "rrf_k": s.rrf_k,
        "min_dense_score": s.min_dense_score,
        "min_bm25_score": s.min_bm25_score,
        "generation_mode": pipeline.generator.mode,
        "freeze_commit": freeze_commit(s),
    }
    if s.qdrant_url:
        config["qdrant_server"] = pipeline.store.client.info().version
    return config


def results_payload(summary: EvalSummary, ablation_final: dict, config: dict) -> dict:
    return {
        "config": config,
        "metrics": {key: getattr(summary, key) for key, _ in METRICS},
        "ablation": ablation_final,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_cases": summary.n_cases,
    }


def _ablation_table(ablation: dict) -> list[str]:
    lines = ["| Retrieval | recall@3 | MRR@3 |", "|---|---|---|"]
    for mode in ("dense", "bm25", "hybrid"):
        m = ablation[mode]
        lines.append(f"| {mode} | {_fmt(m['recall_at_k'])} | {_fmt(m['mrr'])} |")
    return lines


def _row_line(r) -> str:
    def yes_no(value: bool | None) -> str:
        return "n/a" if value is None else ("yes" if value else "no")

    status = r.status + (f" ({r.abstention_reason})" if r.abstention_reason else "")
    expected = ", ".join(r.expected_sources) or "(abstain)"
    dense = "n/a" if r.top_dense is None else f"{r.top_dense:.2f}"
    bm25 = "n/a" if r.top_bm25 is None else f"{r.top_bm25:.2f}"
    return (
        f"| {r.id} | {expected} | {', '.join(r.retrieved_docs)} | {dense} | {bm25} | "
        f"{status} | {_fmt(r.relevance)} | {yes_no(r.citation_correct)} | "
        f"{yes_no(r.faithful)} | {', '.join(r.safety_events) or '-'} |"
    )


def render_report(
    summary: EvalSummary,
    ablation_final: dict,
    ablation_calibration: dict,
    calibration: dict,
    config: dict,
    analysis_md: str,
) -> str:
    out = ["# Northstar support RAG: evaluation report", ""]
    out.append(
        f"{summary.n_cases} cases, run end to end through `RAGPipeline.answer()` "
        f"(the same path as the CLI and the web app). Generation mode: `{summary.mode}`."
    )

    out += ["", "## 1. Configuration", "", "| Setting | Value |", "|---|---|"]
    for key, value in config.items():
        out.append(f"| {key} | `{value}` |")
    out += [
        "",
        (
            f"The gate thresholds were selected on `calibration.json` and frozen in commit "
            f"`{config.get('freeze_commit', 'unknown')}` **before** `questions.json` was run."
        ),
    ]

    out += ["", "## 2. Metric rubric", "", RUBRIC]

    out += ["## 3. Results", "", "| Metric | Value |", "|---|---|"]
    out += [f"| {label} | {_fmt(getattr(summary, key))} |" for key, label in METRICS]

    out += ["", "## 4. Retrieval ablation (dense vs bm25 vs hybrid)", ""]
    out += ["Final set (`questions.json`):", ""] + _ablation_table(ablation_final)
    out += ["", "Calibration set:", ""] + _ablation_table(ablation_calibration)

    out += [
        "",
        "## 5. Per-question results",
        "",
        (
            "| id | expected | retrieved (top 3) | top dense | top bm25 | status | relevance "
            "| citations ok | faithful | safety |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    out += [_row_line(r) for r in summary.rows]

    sel = calibration["selected"]
    out += [
        "",
        "## 6. Threshold decision",
        "",
        (
            f"Grid searched on `{calibration['cases_file']}`. Cell = weighted errors "
            "(2 x false answers + false abstentions; a false answer costs double because "
            "a wrong policy answer is worse than a handoff)."
        ),
        "",
    ]
    rows = calibration["rows"]
    bm25_values = sorted({r["min_bm25"] for r in rows})
    out.append("| dense \\ bm25 | " + " | ".join(f"{b}" for b in bm25_values) + " |")
    out.append("|---" * (len(bm25_values) + 1) + "|")
    for dense in sorted({r["min_dense"] for r in rows}):
        cells = {
            r["min_bm25"]: 2 * r["false_answers"] + r["false_abstentions"]
            for r in rows
            if r["min_dense"] == dense
        }
        out.append(f"| {dense:.2f} | " + " | ".join(str(cells[b]) for b in bm25_values) + " |")
    out += [
        "",
        (
            f"**Selected: dense >= {sel['min_dense']} and bm25 > {sel['min_bm25']}** "
            f"({sel['errors']} errors). Tie-break: fewest errors, then the lowest BM25 floor, "
            "then the middle dense value of the tied range (furthest from both edges)."
        ),
    ]

    out += ["", "## 7. Analysis", "", analysis_md.strip(), ""]
    return "\n".join(out)
