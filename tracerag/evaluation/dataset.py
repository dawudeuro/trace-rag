"""Pemuatan set soal dan pencarian posisi kutipan bukti di teks sumber."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..retrieval.base import Chunk

PageKey = tuple[str, int]  # (doc_key, page_num)


class DatasetError(Exception):
    """Set soal tidak valid atau tidak cocok dengan korpus."""


@dataclass(frozen=True)
class Evidence:
    doc_key: str
    page_num: int
    quote: str


@dataclass(frozen=True)
class EvidenceSpan:
    """Posisi sebuah kutipan di teks halaman aslinya."""

    doc_key: str
    page_num: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answerable: bool
    style: str  # "direct" | "paraphrase" | "unanswerable"
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class EvalSet:
    name: str
    questions: tuple[Question, ...]

    @property
    def answerable(self) -> list[Question]:
        return [q for q in self.questions if q.answerable]

    @property
    def unanswerable(self) -> list[Question]:
        return [q for q in self.questions if not q.answerable]


def load_eval_set(path: Path) -> EvalSet:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        questions = tuple(
            Question(
                id=q["id"],
                question=q["question"],
                answerable=q["answerable"],
                style=q["style"],
                evidence=tuple(Evidence(**e) for e in q["evidence"]),
            )
            for q in data["questions"]
        )
        eval_set = EvalSet(data["name"], questions)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DatasetError(f"Set soal tidak dapat dibaca: {path} ({exc!r})") from exc

    if len({q.id for q in questions}) != len(questions):
        raise DatasetError("id soal harus unik")
    for q in questions:
        if q.answerable != bool(q.evidence):
            raise DatasetError(f"{q.id}: soal answerable wajib punya evidence, dan sebaliknya")
    return eval_set


def rebuild_pages(chunks: Iterable[Chunk]) -> dict[PageKey, str]:
    """Susun ulang teks halaman dari chunk dan posisinya.

    Setiap kata tercakup oleh minimal satu chunk, jadi yang hilang hanyalah
    spasi di antara chunk. Posisi karakternya sama dengan dokumen asli.
    """
    pages: dict[PageKey, list[str]] = {}
    for chunk in chunks:
        buffer = pages.setdefault((chunk.doc_key, chunk.page_num), [])
        buffer.extend(" " * (chunk.char_end - len(buffer)))
        buffer[chunk.char_start : chunk.char_end] = chunk.text
    return {key: "".join(buffer) for key, buffer in pages.items()}


def locate(evidence: Evidence, pages: dict[PageKey, str]) -> EvidenceSpan:
    """Cari kutipan tanpa memedulikan perbedaan spasi dan ganti baris."""
    pattern = r"\s+".join(re.escape(word) for word in evidence.quote.split())
    page = pages.get((evidence.doc_key, evidence.page_num), "")
    match = re.search(pattern, page) if pattern else None
    if match is None:
        raise DatasetError(
            f"Kutipan tidak ditemukan di [{evidence.doc_key}, p.{evidence.page_num}]: "
            f"{evidence.quote[:60]!r}"
        )
    return EvidenceSpan(evidence.doc_key, evidence.page_num, *match.span())
