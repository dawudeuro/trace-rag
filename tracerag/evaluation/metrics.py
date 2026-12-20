"""Metrik retrieval tingkat bukti (evidence) dan tingkat dokumen."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..retrieval.base import Chunk, RetrievalResult
from ..retrieval.tokenizer import content_tokens
from .dataset import Evidence, EvidenceSpan

MIN_OVERLAP = 0.5


@dataclass(frozen=True)
class QuestionMetrics:
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    doc_recall_at_k: float
    relevant_ranks: list[int]


def contains_evidence(
    chunk: Chunk | RetrievalResult, span: EvidenceSpan, min_overlap: float = MIN_OVERLAP
) -> bool:
    """True bila chunk memuat minimal `min_overlap` dari rentang kutipan."""
    if (chunk.doc_key, chunk.page_num) != (span.doc_key, span.page_num):
        return False
    shared = min(chunk.char_end, span.char_end) - max(chunk.char_start, span.char_start)
    return shared >= min_overlap * (span.char_end - span.char_start)


def evaluate_ranking(
    results: Sequence[RetrievalResult], spans: Sequence[EvidenceSpan], top_k: int
) -> QuestionMetrics:
    """Nilai satu daftar hasil terhadap bukti soal tersebut.

    - Precision@K: chunk relevan dibagi K, walaupun hasilnya kurang dari K.
    - Recall@K: bukti unik yang ditemukan; dua chunk dengan bukti sama dihitung sekali.
    - Reciprocal rank: 1 / peringkat chunk relevan pertama, atau 0.
    """
    if not spans:
        raise ValueError("metrik retrieval hanya berlaku untuk soal yang punya bukti")
    if top_k < 1:
        raise ValueError("top_k harus minimal 1")
    top = results[:top_k]
    relevant_ranks = [
        rank
        for rank, result in enumerate(top, start=1)
        if any(contains_evidence(result, span) for span in spans)
    ]
    found = sum(any(contains_evidence(r, span) for r in top) for span in spans)
    expected_docs = {span.doc_key for span in spans}
    return QuestionMetrics(
        precision_at_k=len(relevant_ranks) / top_k,
        recall_at_k=found / len(spans),
        reciprocal_rank=1 / relevant_ranks[0] if relevant_ranks else 0.0,
        doc_recall_at_k=len(expected_docs & {r.doc_key for r in top}) / len(expected_docs),
        relevant_ranks=relevant_ranks,
    )


def answer_evidence_recall(answer: str, evidence: Sequence[Evidence]) -> float:
    """Porsi bukti yang isinya muncul di jawaban (minimal separuh kata isi kutipan).

    Berbeda dari groundedness: jawaban bisa didukung sumber tetapi tidak
    menjawab pertanyaannya.
    """
    words = set(content_tokens(answer))

    def covered(item: Evidence) -> bool:
        quote = set(content_tokens(item.quote))
        return len(quote & words) >= MIN_OVERLAP * len(quote)

    return mean([float(covered(e)) for e in evidence])


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
