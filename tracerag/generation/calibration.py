"""Menyetel ambang penolakan dari set kalibrasi, terpisah dari soal uji."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..retrieval.base import BaseRetriever
from .generator import RefusalPolicy

if TYPE_CHECKING:
    from ..evaluation.dataset import EvalSet


@dataclass(frozen=True)
class CalibrationResult:
    policy: RefusalPolicy
    rejection_rate: float
    false_refusal_rate: float
    samples: int


def calibrate(
    retrievers: Sequence[BaseRetriever], eval_set: EvalSet, top_k: int = 5
) -> CalibrationResult:
    """Cari ambang yang memisahkan soal answerable dan unanswerable.

    Cakupan kata: titik tengah antar-nilai dengan balanced accuracy terbaik;
    bila seri, dipilih celah terlebar. Semantic dan BM25: sedikit di bawah nilai
    answerable terendah yang lolos cakupan, sehingga syarat kedua tidak
    menambah penolakan keliru pada set kalibrasi.
    """
    samples = [
        (q.answerable, r.search(q.question, top_k)) for r in retrievers for q in eval_set.questions
    ]
    coverage = [(ok, res[0].query_term_coverage if res else 0.0) for ok, res in samples]
    positives = [c for ok, c in coverage if ok]
    negatives = [c for ok, c in coverage if not ok]
    if not positives or not negatives:
        raise ValueError("kalibrasi memerlukan soal answerable dan unanswerable")

    def quality(gap: tuple[float, float]) -> tuple[float, float]:
        threshold = sum(gap) / 2
        kept = sum(c >= threshold for c in positives) / len(positives)
        rejected = sum(c < threshold for c in negatives) / len(negatives)
        return round(kept + rejected, 9), gap[1] - gap[0]

    levels = sorted(set(positives + negatives) | {0.0, 1.0})
    low, high = max(zip(levels, levels[1:]), key=quality)
    min_coverage = round((low + high) / 2, 2)

    accepted = [
        res[0] for ok, res in samples if ok and res and res[0].query_term_coverage >= min_coverage
    ]
    semantic = [r.semantic_score for r in accepted if r.semantic_score is not None]
    bm25 = [r.bm25_score for r in accepted if r.bm25_score is not None]
    policy = RefusalPolicy(
        min_term_coverage=min_coverage,
        min_semantic_score=_round_down(min(semantic, default=0.0)),
        min_bm25_score=_round_down(min(bm25, default=0.0)),
    )
    refused = [(ok, policy.refusal_reason(res) is not None) for ok, res in samples]
    return CalibrationResult(
        policy=policy,
        rejection_rate=sum(r for ok, r in refused if not ok) / len(negatives),
        false_refusal_rate=sum(r for ok, r in refused if ok) / len(positives),
        samples=len(samples),
    )


def _round_down(value: float) -> float:
    return math.floor(value * 100) / 100
