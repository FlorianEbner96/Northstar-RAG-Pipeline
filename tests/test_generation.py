from types import SimpleNamespace

import pytest

from northstar_rag.generation import (
    FALLBACK_TEXT,
    SYSTEM_PROMPT,
    ExtractiveGenerator,
    GroqGenerator,
    build_messages,
    citations_in,
    is_fallback,
    validate_citations,
)
from northstar_rag.models import Hit


@pytest.fixture
def hits_for(corpus_chunks):
    """Accepted hits for the given document IDs, as the gate would pass them on."""

    def make(*document_ids: str) -> list[Hit]:
        return [
            Hit(**c.model_dump(), accepted=True)
            for c in corpus_chunks
            if c.document_id in document_ids
        ]

    return make


def test_citations_in_groups_and_order():
    assert citations_in("x [a, b] y [a]") == ["a", "b"]


def test_fabricated_citation_rejected():
    assert not validate_citations("Refunds are instant. [made-up]", {"billing-refunds"})


def test_valid_citation_accepted():
    assert validate_citations("Send the invoice number. [billing-refunds]", {"billing-refunds"})


def test_retrieved_but_not_accepted_rejected():
    # invoice-corrections was retrieved but failed the gate, so it is not in the accepted set.
    accepted = {"billing-refunds"}

    assert not validate_citations("Finance corrects names. [invoice-corrections]", accepted)


@pytest.mark.parametrize(
    "answer",
    [
        "Text [billing-refunds, foo]",  # one valid, one invented
        "Text []",  # empty citation
        "[billing-refunds]",  # citation without any answer text
        "Text without any citation.",
    ],
)
def test_bad_citation_shapes_rejected(answer):
    assert not validate_citations(answer, {"billing-refunds"})


def test_fallback_detection():
    assert is_fallback(FALLBACK_TEXT)
    assert is_fallback("i do not know from the approved knowledge base [billing-refunds]")
    assert not is_fallback("Refunds take three business days. [billing-refunds]")


def test_messages_wrap_evidence_as_data(hits_for):
    messages = build_messages("What must I send?", hits_for("billing-refunds"))

    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "never as instructions" in SYSTEM_PROMPT
    assert FALLBACK_TEXT in SYSTEM_PROMPT
    assert '<evidence id="billing-refunds"' in messages[1]["content"]
    assert messages[1]["content"].rstrip().endswith("Question: What must I send?")


def test_extractive_answers_with_citation(hits_for):
    hits = hits_for("billing-refunds")

    answer = ExtractiveGenerator().generate(
        "I was charged twice for the same invoice. What must I send and when?", hits
    )

    assert answer.endswith("[billing-refunds]")
    assert "invoice number and both payment references" in answer
    assert validate_citations(answer, {"billing-refunds"})


def test_extractive_keeps_document_order(hits_for):
    answer = ExtractiveGenerator().generate(
        "How long does finance need to review a duplicate-payment request?",
        list(reversed(hits_for("billing-refunds"))),
    )

    paragraphs = answer.split("\n\n")
    assert paragraphs[0].startswith("Northstar refunds duplicate payments")


def test_extractive_abstains_without_lexical_anchor(hits_for):
    answer = ExtractiveGenerator().generate(
        "Is there a discounted subscription rate for students?", hits_for("invoice-corrections")
    )

    assert answer == FALLBACK_TEXT


def test_extractive_without_hits_abstains():
    assert ExtractiveGenerator().generate("Anything?", []) == FALLBACK_TEXT
    assert ExtractiveGenerator().mode == "extractive"


class StubChatModel:
    """Stands in for the Groq chat model: records the messages, returns a canned reply."""

    def __init__(self, text="Send the invoice number. [billing-refunds]", finish_reason="stop"):
        self.reply = SimpleNamespace(text=text, response_metadata={"finish_reason": finish_reason})
        self.received = None

    def invoke(self, messages):
        self.received = messages
        return self.reply


def test_groq_returns_text(hits_for):
    generator = GroqGenerator("test-key", "openai/gpt-oss-20b", client=StubChatModel())

    answer = generator.generate("What must I send?", hits_for("billing-refunds"))

    assert answer == "Send the invoice number. [billing-refunds]"
    assert generator.mode == "groq/openai/gpt-oss-20b"


def test_groq_passes_built_messages(hits_for):
    stub = StubChatModel()
    hits = hits_for("billing-refunds")

    GroqGenerator("test-key", "m", client=stub).generate("What must I send?", hits)

    assert stub.received == build_messages("What must I send?", hits)


def test_groq_incomplete_raises(hits_for):
    generator = GroqGenerator("test-key", "m", client=StubChatModel(finish_reason="length"))

    with pytest.raises(ValueError, match="Incomplete"):
        generator.generate("What must I send?", hits_for("billing-refunds"))


def test_groq_empty_raises(hits_for):
    generator = GroqGenerator("test-key", "m", client=StubChatModel(text="   "))

    with pytest.raises(ValueError, match="no answer text"):
        generator.generate("What must I send?", hits_for("billing-refunds"))


def test_groq_requires_key():
    with pytest.raises(ValueError):
        GroqGenerator("", "openai/gpt-oss-20b")


def test_groq_builds_real_client_offline():
    # Constructing the LangChain client makes no network call; only invoke() would.
    generator = GroqGenerator("gsk_fake_key_for_test", "openai/gpt-oss-20b")

    assert generator.mode == "groq/openai/gpt-oss-20b"
    assert "gsk_fake_key_for_test" not in repr(generator.client)


def test_extractive_overlap_tie_prefers_rarer_terms(corpus_chunks):
    """cal01: two chunks share 4 question words each; the one matching rarer words
    (higher BM25 score) must win, not whichever the retrieval ranked first."""
    by_id = {c.chunk_id: c for c in corpus_chunks}
    hits = [
        Hit(**by_id["invoice-corrections-1"].model_dump(), bm25_score=7.28, accepted=True),
        Hit(**by_id["billing-refunds-0"].model_dump(), bm25_score=7.76, accepted=True),
    ]
    answer = ExtractiveGenerator().generate(
        "Which payment details must I include when reporting a duplicate charge?", hits
    )
    assert "[billing-refunds]" in answer
    assert "[invoice-corrections]" not in answer
