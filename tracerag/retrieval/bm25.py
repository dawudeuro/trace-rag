"""Okapi BM25 dari nol dengan NumPy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from .base import BaseRetriever, Chunk, RetrievalResult, check_top_k, rank_positive, unique_terms
from .tokenizer import content_tokens


class BM25Retriever(BaseRetriever):
    """Bobot setiap pasangan (chunk, kata) dihitung sekali saat indeks dibangun:

        idf(t) = ln((N - df + 0.5) / (df + 0.5) + 1)
        w(d, t) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    Skor query adalah jumlah bobot kata-kata uniknya. Matriks disimpan padat
    karena korpus lokal kecil.
    """

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(chunks)
        counts = [Counter(content_tokens(c.text)) for c in self.chunks]
        self.vocabulary = {t: i for i, t in enumerate(sorted(set().union(*counts)))}

        tf = np.zeros((len(counts), len(self.vocabulary)))
        for row, counter in enumerate(counts):
            for term, count in counter.items():
                tf[row, self.vocabulary[term]] = count

        df = (tf > 0).sum(axis=0)
        self.idf = np.log((len(counts) - df + 0.5) / (df + 0.5) + 1)
        lengths = tf.sum(axis=1, keepdims=True)
        average = lengths.mean() if lengths.any() else 1.0
        length_norm = k1 * (1 - b + b * lengths / average)
        with np.errstate(divide="ignore", invalid="ignore"):
            saturation = np.where(tf > 0, tf * (k1 + 1) / (tf + length_norm), 0.0)
        self._weights = self.idf * saturation

    def scores(self, query: str) -> np.ndarray:
        columns = [self.vocabulary[t] for t in unique_terms(query) if t in self.vocabulary]
        return self._weights[:, columns].sum(axis=1)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        check_top_k(top_k)
        terms = unique_terms(query)
        return [
            self._result(i, terms, score, bm25=(score, rank))
            for i, score, rank in rank_positive(self.scores(query))[:top_k]
        ]
