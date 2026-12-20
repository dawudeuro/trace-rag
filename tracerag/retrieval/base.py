"""Tipe data dan kontrak bersama untuk semua retriever."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .tokenizer import content_tokens


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_key: str
    page_num: int
    char_start: int
    char_end: int
    text: str


@dataclass(frozen=True)
class RetrievalResult:
    """Satu chunk hasil pencarian beserta rincian skornya.

    Skor dan peringkat bernilai None bila metode itu tidak dipakai, atau bila
    metode itu tidak menganggap chunk ini cocok sama sekali (skor <= 0).
    """

    chunk_id: int
    doc_key: str
    page_num: int
    char_start: int
    char_end: int
    text: str
    score: float
    bm25_score: float | None
    semantic_score: float | None
    bm25_rank: int | None
    semantic_rank: int | None
    matched_terms: list[str]
    query_term_coverage: float


def chunks_from_rows(rows: Iterable[Mapping]) -> list[Chunk]:
    """Ubah baris `Storage.get_chunks` menjadi objek Chunk."""
    return [
        Chunk(
            chunk_id=r["id"],
            doc_key=r["doc_key"],
            page_num=r["page_num"],
            char_start=r["char_start"],
            char_end=r["char_end"],
            text=r["text"],
        )
        for r in rows
    ]


class BaseRetriever(ABC):
    name: str

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._terms = [frozenset(content_tokens(c.text)) for c in self.chunks]

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Chunk paling relevan, terurut; kosong bila tidak ada yang cocok."""

    def _result(
        self,
        index: int,
        query_terms: list[str],
        score: float,
        bm25: tuple[float, int] | None = None,
        semantic: tuple[float, int] | None = None,
    ) -> RetrievalResult:
        chunk = self.chunks[index]
        matched = [t for t in query_terms if t in self._terms[index]]
        return RetrievalResult(
            chunk_id=chunk.chunk_id,
            doc_key=chunk.doc_key,
            page_num=chunk.page_num,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            text=chunk.text,
            score=score,
            bm25_score=bm25[0] if bm25 else None,
            semantic_score=semantic[0] if semantic else None,
            bm25_rank=bm25[1] if bm25 else None,
            semantic_rank=semantic[1] if semantic else None,
            matched_terms=matched,
            query_term_coverage=len(matched) / len(query_terms) if query_terms else 0.0,
        )


def unique_terms(query: str) -> list[str]:
    """Kata isi unik dari query, dalam urutan kemunculan."""
    return list(dict.fromkeys(content_tokens(query)))


def rank_positive(scores: np.ndarray) -> list[tuple[int, float, int]]:
    """(indeks, skor, peringkat) untuk skor > 0; seri diputus oleh urutan korpus."""
    order = np.argsort(-scores, kind="stable")
    return [
        (int(i), float(scores[i]), rank)
        for rank, i in enumerate((i for i in order if scores[i] > 0), start=1)
    ]


def check_top_k(top_k: int) -> None:
    if top_k < 1:
        raise ValueError("top_k harus minimal 1")
