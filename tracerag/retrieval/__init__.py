"""Pencarian BM25, semantic, dan hybrid."""

from __future__ import annotations

from collections.abc import Sequence

from ..config import TraceConfig
from .base import BaseRetriever, Chunk, RetrievalResult, chunks_from_rows
from .bm25 import BM25Retriever
from .hybrid import HybridRRFRetriever
from .knowledge_map import KnowledgeMap, MapPoint, build_knowledge_map
from .semantic import BaseEmbeddingProvider, LSAEmbeddingProvider, LSARetriever

RETRIEVERS = ("bm25", "semantic", "hybrid")

__all__ = [
    "RETRIEVERS",
    "BM25Retriever",
    "BaseEmbeddingProvider",
    "BaseRetriever",
    "Chunk",
    "HybridRRFRetriever",
    "KnowledgeMap",
    "LSAEmbeddingProvider",
    "LSARetriever",
    "MapPoint",
    "RetrievalResult",
    "build_knowledge_map",
    "build_retriever",
    "chunks_from_rows",
]


def build_retriever(
    name: str, chunks: Sequence[Chunk], config: TraceConfig | None = None
) -> BaseRetriever:
    config = config or TraceConfig()
    if name not in RETRIEVERS:
        raise ValueError(f"retriever tidak dikenal: {name}")
    if not chunks:
        raise ValueError("tidak ada chunk untuk diindeks")
    if name == "bm25":
        return BM25Retriever(chunks, config.bm25_k1, config.bm25_b)
    semantic = LSARetriever(chunks, config.lsa_components, config.random_state)
    if name == "semantic":
        return semantic
    return HybridRRFRetriever(
        BM25Retriever(chunks, config.bm25_k1, config.bm25_b),
        semantic,
        config.rrf_k,
        config.rrf_weight_bm25,
        config.rrf_weight_semantic,
    )
