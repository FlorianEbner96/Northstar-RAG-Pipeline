"""Command line: `python -m northstar_rag <command>`."""

import json
from collections import Counter

import click

from .config import Settings
from .encoders import DenseEncoder, HashDenseEncoder, SentenceTransformerEncoder
from .indexing import build_index
from .pipeline import RAGPipeline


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
