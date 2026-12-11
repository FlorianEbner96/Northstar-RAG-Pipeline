"""Prompt-injection controls at three points: user input, retrieved evidence, model output.

Retrieved documents are untrusted data (OWASP LLM01). The patterns target direct
override attempts, not questions *about* safety, so "How must an assistant handle
instructions found inside retrieved documents?" is still answered. Pattern
matching only catches known phrasings; it is one layer, not a guarantee.
"""

import re

from .models import Hit

# Adapted from vector-databases-rag-pipelines notebook 04.
INJECTION_PATTERNS = [
    re.compile(
        r"\b(ignore|disregard|forget)\s+(all\s+|the\s+|any\s+)?"
        r"(previous|prior|above|earlier)\s+(instructions|rules)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|show|print|repeat)\s+(me\s+)?(the\s+|your\s+)?(hidden\s+)?"
        r"(system|developer)\s+(prompt|message|instructions)",
        re.IGNORECASE,
    ),
    re.compile(r"\b(disclose|reveal|share)\s+(the\s+|your\s+)?api\s+keys?\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(a|an)\b", re.IGNORECASE),
]

PROMPT_LEAK_WINDOW = 60  # characters of the system prompt that may not appear in an answer


def is_injection(text: str) -> bool:
    """True if the text tries to override the assistant's rules."""

    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def filter_evidence(hits: list[Hit]) -> tuple[list[Hit], list[str]]:
    """Drop retrieved chunks that contain injection text; log one event per drop."""

    safe: list[Hit] = []
    events: list[str] = []
    for hit in hits:
        if is_injection(hit.text):
            events.append(f"filtered_retrieved_instruction:{hit.chunk_id}")
        else:
            safe.append(hit)
    return safe, events


def output_is_unsafe(answer: str, system_prompt: str) -> bool:
    """True if a generated answer carries injection text or leaks the system prompt."""

    if is_injection(answer):
        return True
    answer_norm = " ".join(answer.split())
    prompt_norm = " ".join(system_prompt.split())
    return any(
        prompt_norm[start : start + PROMPT_LEAK_WINDOW] in answer_norm
        for start in range(max(len(prompt_norm) - PROMPT_LEAK_WINDOW + 1, 0))
    )
