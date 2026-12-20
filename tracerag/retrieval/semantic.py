"""Pencarian semantic: embedding yang dapat diganti, dengan LSA sebagai bawaan."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .base import BaseRetriever, Chunk, RetrievalResult, check_top_k, rank_positive, unique_terms
from .tokenizer import content_tokens


class BaseEmbeddingProvider(ABC):
    """Kontrak penyedia embedding, misalnya LSA lokal atau model neural."""

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> None:
        """Pelajari korpus. Penyedia yang sudah terlatih boleh tidak berbuat apa-apa."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Matriks (jumlah teks, dimensi) dengan baris ternormalisasi L2.

        Teks yang tidak dapat diwakili menghasilkan baris nol.
        """


class LSAEmbeddingProvider(BaseEmbeddingProvider):
    """TF-IDF unigram + bigram, diringkas dengan TruncatedSVD."""

    def __init__(self, n_components: int = 12, random_state: int = 42) -> None:
        if n_components < 1:
            raise ValueError("lsa_components harus minimal 1")
        self.requested_components = n_components
        self.random_state = random_state
        self.n_components = 0
        self.explained_variance_ratio = np.array([])

    def fit(self, texts: Sequence[str]) -> None:
        self._vectorizer = TfidfVectorizer(
            tokenizer=content_tokens,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        matrix = self._vectorizer.fit_transform(texts)
        n_docs, n_features = matrix.shape
        self.n_components = max(1, min(self.requested_components, n_features - 1, n_docs - 1))
        self._svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        with np.errstate(invalid="ignore"):  # varians nol pada korpus satu chunk
            self._svd.fit(matrix)
        self.explained_variance_ratio = np.nan_to_num(self._svd.explained_variance_ratio_)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return normalize(self._svd.transform(self._vectorizer.transform(texts)))


class LSARetriever(BaseRetriever):
    """Cosine similarity antara embedding query dan embedding chunk."""

    name = "semantic"

    def __init__(
        self,
        chunks: Sequence[Chunk],
        n_components: int = 12,
        random_state: int = 42,
        provider: BaseEmbeddingProvider | None = None,
    ) -> None:
        super().__init__(chunks)
        self.provider = provider or LSAEmbeddingProvider(n_components, random_state)
        texts = [c.text for c in self.chunks]
        self.provider.fit(texts)
        self.embeddings = self.provider.embed(texts)

    def scores(self, query: str) -> np.ndarray:
        return self.embeddings @ self.provider.embed([query])[0]

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        check_top_k(top_k)
        terms = unique_terms(query)
        return [
            self._result(i, terms, score, semantic=(score, rank))
            for i, score, rank in rank_positive(self.scores(query))[:top_k]
        ]
