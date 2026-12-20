"""Penyimpanan SQLite untuk dokumen, chunk, dan hasil evaluasi."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .ingestion.chunker import ChunkRecord
from .ingestion.loader import LoadedDocument

if TYPE_CHECKING:
    from .evaluation.runner import EvalRun

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_key TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    title TEXT NOT NULL,
    num_pages INTEGER NOT NULL DEFAULT 1,
    sha256 TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_num INTEGER NOT NULL DEFAULT 1,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE,
    UNIQUE(doc_id, strategy, chunk_index)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_name TEXT NOT NULL,
    retriever_type TEXT NOT NULL,
    chunk_strategy TEXT NOT NULL,
    lsa_components INTEGER,
    top_k INTEGER NOT NULL,
    precision_at_k REAL NOT NULL,
    recall_at_k REAL NOT NULL,
    doc_recall_at_k REAL,
    mrr REAL NOT NULL,
    rejection_rate REAL,
    false_refusal_rate REAL,
    avg_groundedness REAL,
    avg_latency_ms REAL NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    """Pembungkus koneksi SQLite. Gunakan sebagai context manager."""

    def __init__(self, db_path: Path | str) -> None:
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        # SQLite mematikan foreign key secara default, per koneksi.
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def get_document(self, doc_key: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM documents WHERE doc_key = ?", (doc_key,)
        ).fetchone()

    def is_current(self, doc: LoadedDocument) -> bool:
        """True bila dokumen dengan isi yang sama persis sudah tersimpan."""
        row = self.get_document(doc.doc_key)
        return row is not None and row["sha256"] == doc.sha256

    def save_document(self, doc: LoadedDocument, chunks: Iterable[ChunkRecord]) -> str:
        """Simpan dokumen beserta seluruh chunk-nya dalam satu transaksi.

        Chunk lama milik dokumen yang sama diganti. Mengembalikan "new" atau
        "updated". Pemanggil memakai `is_current` untuk melewati dokumen yang
        tidak berubah.
        """
        now = _now()
        values = (doc.filename, doc.file_type, doc.title, len(doc.pages), doc.sha256, now)
        with self.conn:
            row = self.get_document(doc.doc_key)
            if row is None:
                doc_id = self.conn.execute(
                    "INSERT INTO documents"
                    " (filename, file_type, title, num_pages, sha256, ingested_at, doc_key)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (*values, doc.doc_key),
                ).lastrowid
            else:
                doc_id = row["id"]
                self.conn.execute(
                    "UPDATE documents SET filename = ?, file_type = ?, title = ?,"
                    " num_pages = ?, sha256 = ?, ingested_at = ? WHERE id = ?",
                    (*values, doc_id),
                )
                self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self.conn.executemany(
                "INSERT INTO chunks (doc_id, strategy, chunk_index, page_num,"
                " char_start, char_end, text, token_count)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        doc_id,
                        c.strategy,
                        c.chunk_index,
                        c.page_num,
                        c.char_start,
                        c.char_end,
                        c.text,
                        c.token_count,
                    )
                    for c in chunks
                ],
            )
        return "new" if row is None else "updated"

    def delete_document(self, doc_key: str) -> bool:
        with self.conn:
            cursor = self.conn.execute("DELETE FROM documents WHERE doc_key = ?", (doc_key,))
        return cursor.rowcount > 0

    def corpus_version(self) -> tuple[int, int]:
        """Berubah setiap kali chunk ditambah, diganti, atau dihapus."""
        row = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
        return row[0], row[1]

    def list_documents(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM documents ORDER BY doc_key").fetchall()

    def get_chunks(self, strategy: str) -> list[sqlite3.Row]:
        """Semua chunk satu strategi, dengan `doc_key`, dalam urutan stabil."""
        return self.conn.execute(
            "SELECT c.*, d.doc_key FROM chunks c JOIN documents d ON d.id = c.doc_id"
            " WHERE c.strategy = ? ORDER BY d.doc_key, c.chunk_index",
            (strategy,),
        ).fetchall()

    def chunk_counts(self) -> dict[tuple[str, str], int]:
        """Jumlah chunk per (doc_key, strategy)."""
        rows = self.conn.execute(
            "SELECT d.doc_key, c.strategy, COUNT(*) AS n FROM chunks c"
            " JOIN documents d ON d.id = c.doc_id GROUP BY d.doc_key, c.strategy"
        )
        return {(r["doc_key"], r["strategy"]): r["n"] for r in rows}

    def strategy_stats(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT strategy, COUNT(*) AS chunks, MIN(token_count) AS min_words,"
            " AVG(token_count) AS avg_words, MAX(token_count) AS max_words,"
            " SUM(token_count) AS total_words"
            " FROM chunks GROUP BY strategy ORDER BY strategy"
        ).fetchall()

    def save_eval_runs(self, runs: Iterable[EvalRun]) -> None:
        now = _now()
        with self.conn:
            self.conn.executemany(
                "INSERT INTO eval_runs (run_name, retriever_type, chunk_strategy,"
                " lsa_components, top_k, precision_at_k, recall_at_k, doc_recall_at_k, mrr,"
                " rejection_rate, false_refusal_rate, avg_groundedness, avg_latency_ms,"
                " details_json, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        r.run_name,
                        r.retriever_type,
                        r.chunk_strategy,
                        r.lsa_components,
                        r.top_k,
                        r.precision_at_k,
                        r.recall_at_k,
                        r.doc_recall_at_k,
                        r.mrr,
                        r.rejection_rate,
                        r.false_refusal_rate,
                        r.avg_groundedness,
                        r.avg_latency_ms,
                        json.dumps(r.details, ensure_ascii=False),
                        now,
                    )
                    for r in runs
                ],
            )

    def list_eval_runs(self, limit: int = 100) -> list[sqlite3.Row]:
        """Riwayat evaluasi, terbaru lebih dulu."""
        return self.conn.execute(
            "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
