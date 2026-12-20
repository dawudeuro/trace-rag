"""Penggabungan BM25 dan semantic dengan Reciprocal Rank Fusion."""

from __future__ import annotations

from .base import BaseRetriever, RetrievalResult, check_top_k, rank_positive, unique_terms
from .bm25 import BM25Retriever
from .semantic import LSARetriever


class HybridRRFRetriever(BaseRetriever):
    """RRF(d) = w_bm25 / (k + rank_bm25(d)) + w_sem / (k + rank_sem(d)).

    Chunk yang tidak muncul pada salah satu daftar hanya mendapat sumbangan
    dari daftar yang memuatnya. Skor RRF hanya mencerminkan urutan; untuk
    menilai relevansi, gunakan skor mentah dan `query_term_coverage`.
    """

    name = "hybrid"

    def __init__(
        self,
        bm25: BM25Retriever,
        semantic: LSARetriever,
        k: int = 60,
        weight_bm25: float = 1.0,
        weight_semantic: float = 1.0,
    ) -> None:
        if bm25.chunks != semantic.chunks:
            raise ValueError("BM25 dan semantic harus memakai daftar chunk yang sama")
        super().__init__(bm25.chunks)
        self.bm25 = bm25
        self.semantic = semantic
        self.k = k
        self.weight_bm25 = weight_bm25
        self.weight_semantic = weight_semantic

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        check_top_k(top_k)
        bm25 = {i: (s, r) for i, s, r in rank_positive(self.bm25.scores(query))}
        semantic = {i: (s, r) for i, s, r in rank_positive(self.semantic.scores(query))}

        fused: dict[int, float] = {}
        for ranking, weight in ((bm25, self.weight_bm25), (semantic, self.weight_semantic)):
            for i, (_, rank) in ranking.items():
                fused[i] = fused.get(i, 0.0) + weight / (self.k + rank)

        terms = unique_terms(query)
        best = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [self._result(i, terms, s, bm25.get(i), semantic.get(i)) for i, s in best]
