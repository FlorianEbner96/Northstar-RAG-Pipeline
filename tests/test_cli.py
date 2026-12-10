from click.testing import CliRunner

from northstar_rag.cli import cli
from northstar_rag.config import Settings
from northstar_rag.encoders import HashDenseEncoder
from northstar_rag.indexing import build_index


def test_build_index_returns_fitted_store():
    store, chunks, sparse = build_index(Settings.from_env(), HashDenseEncoder())

    assert store.count() == len(chunks) == 22
    assert sparse.avg_len is not None
    store.close()


def test_index_smoke():
    result = CliRunner().invoke(cli, ["index", "--smoke"])

    assert result.exit_code == 0, result.output
    assert "billing-refunds" in result.output
    assert "Total chunks: 22" in result.output
    assert '"document_id"' in result.output
    assert "hash-bow (test only)" in result.output
