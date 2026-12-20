"""Konfigurasi terpusat TraceRAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TraceConfig:
    """Parameter default; buat instance baru untuk bereksperimen.

    Semua ukuran chunk dihitung dalam kata (token dipisah spasi).
    """

    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus_sample"
    db_path: Path = PROJECT_ROOT / "data" / "tracerag.db"
    golden_set: Path = PROJECT_ROOT / "data" / "eval_sets" / "golden_qa_v1.json"
    calibration_set: Path = PROJECT_ROOT / "data" / "eval_sets" / "calibration_qa_v1.json"

    fixed_chunk_size: int = 180
    fixed_overlap: int = 30
    paragraph_max_words: int = 200
    recursive_max_words: int = 180
    recursive_overlap_words: int = 35

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    lsa_components: int = 12
    rrf_k: int = 60
    rrf_weight_bm25: float = 1.0
    rrf_weight_semantic: float = 1.0

    # Ambang penolakan; hasil `cli.py calibrate` pada calibration_qa_v1.json.
    min_term_coverage: float = 0.38
    min_semantic_score: float = 0.79
    min_bm25_score: float = 3.78

    # Pasangan dengan MRR hybrid terbaik pada benchmark korpus contoh.
    default_retriever: str = "hybrid"
    default_strategy: str = "paragraph"

    top_k: int = 5
    random_state: int = 42
