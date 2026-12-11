"""Command line: `python -m northstar_rag <command>`."""

import json
import os
from collections import Counter
from pathlib import Path

import click

from .calibration import load_cases, run_grid, select
from .config import Settings
from .encoders import DenseEncoder, HashDenseEncoder, SentenceTransformerEncoder
from .evaluation import ablation
from .evaluation import evaluate as run_evaluation
from .indexing import build_index
from .pipeline import RAGPipeline
from .report import METRICS, render_report, report_config, results_payload


def _dense_encoder(settings: Settings, smoke: bool) -> DenseEncoder:
    if smoke:
        return HashDenseEncoder()
    return SentenceTransformerEncoder(settings.embedding_model, settings.embedding_revision)


@click.group()
def cli() -> None:
    """Northstar support RAG."""


@cli.command()
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def index(smoke: bool) -> None:
    """Rebuild the index from data/knowledge_base and print a summary."""

    settings = Settings.from_env()
    dense = _dense_encoder(settings, smoke)
    store, chunks, sparse = build_index(settings, dense)
    try:
        click.echo("Chunks per document:")
        for document_id, count in sorted(Counter(c.document_id for c in chunks).items()):
            click.echo(f"  {document_id:<28} {count}")
        click.echo(f"Total chunks: {len(chunks)}")
        click.echo(f"Embedding model: {dense.name} (dim {dense.dimension})")
        click.echo(f"BM25: k1={sparse.k1}, b={sparse.b}, avg_len={sparse.avg_len:.2f}")
        click.echo("Collection: " + json.dumps(store.collection_info()))
        click.echo("Sample chunk:")
        click.echo(json.dumps(chunks[0].model_dump(), indent=2))
    finally:
        store.close()


@cli.command()
@click.argument("question")
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def ask(question: str, smoke: bool) -> None:
    """Answer one question and show the evidence behind it."""

    settings = Settings.from_env()
    pipeline = RAGPipeline(settings, dense=_dense_encoder(settings, smoke))
    try:
        result = pipeline.answer(question)
    finally:
        pipeline.close()
    reason = f" ({result.abstention_reason})" if result.abstention_reason else ""
    click.echo(f"Status: {result.status}{reason}   mode: {result.mode}")
    click.echo(f"Answer:\n{result.answer}")
    click.echo(f"Citations: {', '.join(result.citations) or '-'}")
    trace = result.trace
    click.echo(
        f"Evidence (top {trace.top_k}; gate: dense >= {trace.min_dense_score:.2f}"
        f" and bm25 > {trace.min_bm25_score:.2f}):"
    )
    for hit in trace.hits:
        dense_rank = hit.dense_rank or "-"
        bm25_rank = hit.bm25_rank or "-"
        click.echo(
            f"  {'accepted' if hit.accepted else 'rejected'}  {hit.chunk_id:<28}"
            f"  rrf {hit.rrf_score:.4f}"
            f"  dense {hit.dense_score:5.2f} (#{dense_rank})"
            f"  bm25 {hit.bm25_score:5.2f} (#{bm25_rank})"
        )
    click.echo(f"Safety events: {', '.join(trace.safety_events) or '-'}")
    click.echo(f"Latency: {trace.latency_ms:.0f} ms")


@cli.command()
@click.option(
    "--cases",
    "cases_path",
    default="data/evaluation/calibration.json",
    show_default=True,
    help="Labelled cases to calibrate on (never questions.json).",
)
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def calibrate(cases_path: str, smoke: bool) -> None:
    """Score a grid of gate thresholds on the calibration set and suggest the best pair."""

    settings = Settings.from_env()
    path = settings.project_root / cases_path
    if path.name == settings.questions_file.name:
        raise click.UsageError(
            "Refusing to calibrate on questions.json: thresholds must be chosen on "
            "calibration.json and frozen before the final evaluation."
        )
    cases = load_cases(path)
    pipeline = RAGPipeline(settings, dense=_dense_encoder(settings, smoke))
    try:
        rows = run_grid(pipeline, cases)
        chosen = select(rows)
        per_case = []
        for case in cases:
            hits, _ = pipeline.retriever.retrieve(case.question)
            per_case.append(
                {
                    "id": case.id,
                    "should_abstain": case.should_abstain,
                    "top_dense": round(max((h.dense_score for h in hits), default=0.0), 4),
                    "top_bm25": round(max((h.bm25_score for h in hits), default=0.0), 4),
                    "status_at_chosen": pipeline.answer(
                        case.question,
                        min_dense_score=chosen.min_dense,
                        min_bm25_score=chosen.min_bm25,
                    ).status,
                }
            )
    finally:
        pipeline.close()

    bm25_values = sorted({r.min_bm25 for r in rows})
    click.echo("Weighted errors (2 x false answers + false abstentions):")
    click.echo("  dense \\ bm25 " + "".join(f"{b:>6}" for b in bm25_values))
    for dense in sorted({r.min_dense for r in rows}):
        cells = {r.min_bm25: r.errors for r in rows if r.min_dense == dense}
        click.echo(f"  {dense:>12.2f} " + "".join(f"{cells[b]:>6}" for b in bm25_values))
    click.echo("Per case (top scores in the retrieved top-k):")
    for item in per_case:
        expected = "abstain" if item["should_abstain"] else "answer "
        click.echo(
            f"  {item['id']}  expected {expected}  top dense {item['top_dense']:.2f}"
            f"  top bm25 {item['top_bm25']:5.2f}  -> {item['status_at_chosen']}"
        )
    click.echo(
        f"Selected: MIN_DENSE_SCORE={chosen.min_dense}  MIN_BM25_SCORE={chosen.min_bm25}"
        f"  (false answers {chosen.false_answers}, false abstentions {chosen.false_abstentions})"
    )
    if not smoke:
        settings.reports_dir.mkdir(exist_ok=True)
        out = settings.reports_dir / "calibration.json"
        out.write_text(
            json.dumps(
                {
                    "cases_file": Path(cases_path).as_posix(),
                    "embedding_model": pipeline.dense.name,
                    "generator": pipeline.generator.mode,
                    "dense_grid": sorted({r.min_dense for r in rows}),
                    "bm25_grid": bm25_values,
                    "selected": chosen.model_dump(),
                    "per_case": per_case,
                    "rows": [r.model_dump() for r in rows],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        click.echo(f"Wrote {out.relative_to(settings.project_root).as_posix()}")


@cli.command()
@click.option(
    "--cases",
    "cases_path",
    default="data/evaluation/questions.json",
    show_default=True,
    help="Labelled cases to evaluate.",
)
@click.option(
    "--output",
    "output_path",
    default=None,
    help="Where to write the markdown report. Default (only for a real run on "
    "questions.json): reports/evaluation_report.md.",
)
@click.option("--smoke", is_flag=True, help="Use the offline hash encoder (tests only).")
def evaluate(cases_path: str, output_path: str | None, smoke: bool) -> None:
    """Run every case end to end, compare dense/bm25/hybrid, and write the report."""

    settings = Settings.from_env()
    cases_file = settings.project_root / cases_path
    official = cases_file.resolve() == settings.questions_file.resolve() and not smoke
    official_report = settings.reports_dir / "evaluation_report.md"
    if output_path is None and official:
        output_path = official_report.relative_to(settings.project_root).as_posix()
    elif output_path is None or (
        not official and (settings.project_root / output_path).resolve() == official_report
    ):
        raise click.UsageError(
            "Only a real run on questions.json may write reports/evaluation_report.md; "
            "pass --output <file> for smoke or calibration runs."
        )
    calibration = json.loads(
        (settings.reports_dir / "calibration.json").read_text(encoding="utf-8")
    )
    analysis_file = settings.reports_dir / "analysis.md"
    analysis = (
        analysis_file.read_text(encoding="utf-8")
        if analysis_file.exists()
        else "_Analysis not written yet._"
    )
    pipeline = RAGPipeline(settings, dense=_dense_encoder(settings, smoke))
    try:
        summary = run_evaluation(pipeline, load_cases(cases_file))
        ablation_final = ablation(pipeline, load_cases(cases_file))
        ablation_calibration = ablation(pipeline, load_cases(settings.calibration_file))
        config = report_config(pipeline)
    finally:
        pipeline.close()

    for key, label in METRICS:
        value = getattr(summary, key)
        click.echo(f"  {label:<22} {'n/a' if value is None else f'{value:.3f}'}")
    for mode, m in ablation_final.items():
        click.echo(f"  {mode:<7} recall@3 {m['recall_at_k']:.3f}  MRR {m['mrr']:.3f}")

    out = settings.project_root / output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_report(summary, ablation_final, ablation_calibration, calibration, config, analysis),
        encoding="utf-8",
    )
    click.echo(f"Wrote {output_path}")
    if official:
        results = settings.reports_dir / "evaluation_results.json"
        payload = results_payload(summary, ablation_final, config)
        payload["rows"] = [r.model_dump() for r in summary.rows]
        results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        click.echo("Wrote reports/evaluation_results.json")


@cli.command()
@click.option("--host", default=lambda: os.getenv("HOST", "127.0.0.1"), show_default="127.0.0.1")
@click.option(
    "--port", default=lambda: int(os.getenv("PORT", "8000")), show_default="8000", type=int
)
def serve(host: str, port: int) -> None:
    """Start the web app (page, /ask, /metrics, /health)."""

    import uvicorn

    from .api import app

    uvicorn.run(app, host=host, port=port)
