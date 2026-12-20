"""Alur ingest: muat dokumen, potong dengan semua strategi, simpan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import TraceConfig
from ..storage import Storage
from .chunker import build_chunkers
from .loader import DocumentLoadError, find_documents, load_document


@dataclass(frozen=True)
class IngestResult:
    filename: str
    status: str  # "new" | "updated" | "unchanged" | "failed"
    detail: str = ""


def ingest_path(
    path: Path, storage: Storage, config: TraceConfig | None = None, force: bool = False
) -> list[IngestResult]:
    """Ingest satu file atau folder; file yang gagal tidak menghentikan yang lain.

    Deteksi perubahan hanya melihat isi file. Setelah mengubah parameter
    chunking, gunakan `force=True` agar chunk dibangun ulang.
    """
    chunkers = build_chunkers(config)
    results: list[IngestResult] = []
    for file in find_documents(path):
        try:
            doc = load_document(file)
        except DocumentLoadError as exc:
            results.append(IngestResult(file.name, "failed", str(exc)))
            continue
        if not force and storage.is_current(doc):
            results.append(IngestResult(file.name, "unchanged"))
            continue
        chunks = [c for chunker in chunkers.values() for c in chunker.chunk(doc)]
        results.append(IngestResult(file.name, storage.save_document(doc, chunks)))
    return results
