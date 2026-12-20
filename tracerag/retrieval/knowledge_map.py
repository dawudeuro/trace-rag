"""Peta 2D seluruh chunk: PCA untuk posisi, K-Means untuk kelompok topik."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .base import Chunk
from .tokenizer import content_tokens

SNIPPET_LENGTH = 160


@dataclass(frozen=True)
class MapPoint:
    chunk_id: int
    doc_key: str
    page_num: int
    x: float
    y: float
    cluster_id: int
    cluster_label: str
    snippet: str


@dataclass(frozen=True)
class KnowledgeMap:
    points: list[MapPoint]
    cluster_labels: list[str]
    explained_variance: float  # porsi varians yang tertangkap dua sumbu peta


def build_knowledge_map(
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> KnowledgeMap:
    """`n_clusters=None` memilih jumlah klaster dengan silhouette terbaik (3-8)."""
    if len(chunks) != len(embeddings):
        raise ValueError("jumlah chunk dan embedding harus sama")
    if len(chunks) < 3 or embeddings.shape[1] < 2:
        raise ValueError("peta memerlukan minimal 3 chunk dan 2 dimensi embedding")

    pca = PCA(n_components=2, random_state=random_state)
    coordinates = pca.fit_transform(embeddings)
    assignments = _cluster(embeddings, n_clusters, random_state)
    labels = _cluster_labels([c.text for c in chunks], assignments)

    points = [
        MapPoint(
            chunk_id=chunk.chunk_id,
            doc_key=chunk.doc_key,
            page_num=chunk.page_num,
            x=float(x),
            y=float(y),
            cluster_id=int(cluster),
            cluster_label=labels[cluster],
            snippet=_snippet(chunk.text),
        )
        for chunk, (x, y), cluster in zip(chunks, coordinates, assignments)
    ]
    return KnowledgeMap(points, labels, float(pca.explained_variance_ratio_.sum()))


def _cluster(embeddings: np.ndarray, n_clusters: int | None, random_state: int) -> np.ndarray:
    def fit(k: int) -> np.ndarray:
        return KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(embeddings)

    if n_clusters is not None:
        if not 1 <= n_clusters <= len(embeddings):
            raise ValueError("n_clusters di luar rentang jumlah chunk")
        return fit(n_clusters)
    candidates = range(3, min(8, len(embeddings) - 1) + 1)
    if not candidates:
        return fit(1)
    return max((fit(k) for k in candidates), key=lambda a: silhouette_score(embeddings, a))


def _cluster_labels(texts: list[str], assignments: np.ndarray, top_terms: int = 3) -> list[str]:
    """Kata yang paling membedakan tiap klaster dari rata-rata korpus."""
    vectorizer = TfidfVectorizer(
        tokenizer=content_tokens, token_pattern=None, lowercase=False, sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(texts).toarray()
    terms = vectorizer.get_feature_names_out()
    readable = np.array([len(t) > 2 and not t[0].isdigit() for t in terms])
    overall = matrix.mean(axis=0)
    labels = []
    for cluster in range(assignments.max() + 1):
        distinct = np.where(readable, matrix[assignments == cluster].mean(axis=0) - overall, -1)
        labels.append(", ".join(terms[np.argsort(-distinct, kind="stable")[:top_terms]]))
    return labels


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= SNIPPET_LENGTH else flat[:SNIPPET_LENGTH].rsplit(" ", 1)[0] + "…"
