"""Pemuat dokumen PDF, Markdown, dan teks biasa."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_TYPES = {".pdf": "pdf", ".md": "md", ".txt": "txt"}

_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_H1 = re.compile(r"^#\s+(.+?)\s*#*\s*$")


class DocumentLoadError(Exception):
    """Dokumen tidak dapat dibaca atau tidak berisi teks."""


@dataclass(frozen=True)
class PageContent:
    page_num: int  # mulai dari 1
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    doc_key: str
    filename: str
    file_type: str
    title: str
    pages: list[PageContent]
    sha256: str  # hash dari byte file asli


def find_documents(path: Path) -> list[Path]:
    """Daftar dokumen yang didukung: satu file, atau isi langsung sebuah folder.

    Subfolder tidak ditelusuri karena `doc_key` adalah nama file, sehingga dua
    file bernama sama di subfolder berbeda akan saling menimpa.
    """
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise DocumentLoadError(f"Path tidak ditemukan: {path}")
    return sorted(
        p
        for p in path.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_TYPES
    )


def load_document(path: Path) -> LoadedDocument:
    path = Path(path)
    file_type = SUPPORTED_TYPES.get(path.suffix.lower())
    if file_type is None:
        raise DocumentLoadError(f"Tipe file tidak didukung: {path.name}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(f"Gagal membaca {path.name}: {exc}") from exc

    if file_type == "pdf":
        pages, title = _read_pdf(raw, path.name)
    else:
        pages, title = _read_text(raw, path.name, file_type)

    if not any(page.text.strip() for page in pages):
        raise DocumentLoadError(f"Tidak ada teks yang dapat diekstrak dari {path.name}")

    return LoadedDocument(
        doc_key=path.name,
        filename=path.name,
        file_type=file_type,
        title=title or path.stem,
        pages=pages,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_pdf(raw: bytes, name: str) -> tuple[list[PageContent], str]:
    try:
        reader = PdfReader(io.BytesIO(raw))
        # Halaman kosong tetap dicatat agar nomor halaman sama dengan PDF asli.
        pages = [
            PageContent(number, _normalize_newlines(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
        title = (reader.metadata.title or "").strip() if reader.metadata else ""
    except (PyPdfError, ValueError, KeyError) as exc:
        raise DocumentLoadError(f"PDF tidak dapat dibaca: {name} ({exc})") from exc
    return pages, title


def _read_text(raw: bytes, name: str, file_type: str) -> tuple[list[PageContent], str]:
    try:
        text = _normalize_newlines(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(f"{name} bukan teks UTF-8 yang valid") from exc
    title = _markdown_title(text) if file_type == "md" else ""
    return [PageContent(1, text)], title


def _markdown_title(text: str) -> str:
    in_fence = False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (match := _H1.match(line)):
            return match.group(1)
    return ""
