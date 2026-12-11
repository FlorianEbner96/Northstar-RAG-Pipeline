"""Choose the evidence-gate thresholds on the calibration set only.

Every (min_dense, min_bm25) pair in a grid is scored by running the full
pipeline on the calibration cases. A false answer (answering a question that
should abstain) counts double: in support, a confident wrong policy is worse
than "I don't know". The chosen pair is frozen before questions.json is run.
"""

import json
from pathlib import Path
from statistics import median_low

from pydantic import BaseModel, computed_field

from .models import EvalCase
from .pipeline import RAGPipeline

DENSE_GRID = [round(0.20 + 0.05 * i, 2) for i in range(9)]  # 0.20 … 0.60
BM25_GRID = [round(0.5 * i, 1) for i in range(7)]  # 0.0 … 3.0


def load_cases(path: Path) -> list[EvalCase]:
    """Read a labelled question set without changing it."""

    return [EvalCase.model_validate(r) for r in json.loads(path.read_text(encoding="utf-8"))]


class CalibrationRow(BaseModel):
    """Decision errors of one threshold pair on the calibration cases."""

    min_dense: float
    min_bm25: float
    false_answers: int
    false_abstentions: int

    @computed_field
    @property
    def errors(self) -> int:
        return 2 * self.false_answers + self.false_abstentions


def run_grid(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    dense_grid: list[float] = DENSE_GRID,
    bm25_grid: list[float] = BM25_GRID,
) -> list[CalibrationRow]:
    """Run every case through the full pipeline for every threshold pair."""

    rows = []
    for min_dense in dense_grid:
        for min_bm25 in bm25_grid:
            false_answers = false_abstentions = 0
            for case in cases:
                status = pipeline.answer(
                    case.question, min_dense_score=min_dense, min_bm25_score=min_bm25
                ).status
                if case.should_abstain and status == "answered":
                    false_answers += 1
                elif not case.should_abstain and status != "answered":
                    false_abstentions += 1
            rows.append(
                CalibrationRow(
                    min_dense=min_dense,
                    min_bm25=min_bm25,
                    false_answers=false_answers,
                    false_abstentions=false_abstentions,
                )
            )
    return rows


def select(rows: list[CalibrationRow]) -> CalibrationRow:
    """Fewest weighted errors; ties -> smallest bm25 floor, then the middle dense value.

    The bm25 floor is fixed first so that stray cells (a strict keyword floor
    compensating for a loose dense floor) cannot drag the dense choice down.
    Taking the middle of the remaining error-free dense range keeps the largest
    safety margin on both sides instead of sitting at the edge of what 6 cases allow.
    """

    best = min(row.errors for row in rows)
    tied = [row for row in rows if row.errors == best]
    min_bm25 = min(row.min_bm25 for row in tied)
    at_floor = [row for row in tied if row.min_bm25 == min_bm25]
    middle_dense = median_low(sorted(row.min_dense for row in at_floor))
    return next(row for row in at_floor if row.min_dense == middle_dense)
