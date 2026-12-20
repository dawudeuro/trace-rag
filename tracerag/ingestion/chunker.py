"""Tiga strategi pemotongan dokumen.

Semua strategi bekerja dengan rentang karakter (start, end) pada teks halaman,
bukan dengan menyusun ulang string. Karena itu selalu berlaku:

    page.text[chunk.char_start:chunk.char_end] == chunk.text

Chunk tidak pernah melintasi halaman, sehingga satu chunk selalu punya tepat
satu nomor halaman untuk sitasi.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from ..config import TraceConfig
from .loader import LoadedDocument

STRATEGIES = ("fixed", "paragraph", "recursive")

Span = tuple[int, int]

_WORD = re.compile(r"\S+")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_HEADING = re.compile(r"^#{1,6}\s+\S")
# Batas kalimat: tanda akhir diikuti spasi dan awal kalimat baru, atau item daftar baru.
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])[\"')\]*]*\s+(?=[\"'(\[*`]*[A-Z0-9])|\n(?=\s*(?:[-*+]|\d+\.)\s)"
)
_NOT_SENTENCE_END = re.compile(
    r"(?:\b(?:mis|dll|dsb|dst|dkk|hlm|no|vs|etc|al|fig|e\.g|i\.e)|^\s*\d+)\.\Z",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class ChunkRecord:
    strategy: str
    chunk_index: int  # urutan dalam dokumen, mulai dari 0
    page_num: int
    char_start: int
    char_end: int
    text: str
    token_count: int  # jumlah kata


@dataclass(frozen=True)
class TextBlock:
    kind: str  # "heading" | "text" | "code"
    span: Span


class BaseChunker(ABC):
    strategy: str

    def chunk(self, doc: LoadedDocument) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        for page in doc.pages:
            for start, end in self._page_spans(page.text):
                text = page.text[start:end]
                records.append(
                    ChunkRecord(
                        strategy=self.strategy,
                        chunk_index=len(records),
                        page_num=page.page_num,
                        char_start=start,
                        char_end=end,
                        text=text,
                        token_count=count_words(text),
                    )
                )
        return records

    @abstractmethod
    def _page_spans(self, text: str) -> list[Span]:
        """Rentang chunk untuk satu halaman, berurutan."""


class FixedSizeChunker(BaseChunker):
    """Jendela kata berukuran tetap; tidak peduli struktur teks (baseline)."""

    strategy = "fixed"

    def __init__(self, chunk_size: int = 180, overlap: int = 30) -> None:
        _check_sizes(chunk_size, overlap)
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _page_spans(self, text: str) -> list[Span]:
        words = _word_spans(text, (0, len(text)))
        spans: list[Span] = []
        step = self.chunk_size - self.overlap
        for first in range(0, len(words), step):
            window = words[first : first + self.chunk_size]
            spans.append((window[0][0], window[-1][1]))
            if first + self.chunk_size >= len(words):
                break  # jendela berikutnya hanya akan mengulang ekor ini
        return spans


class SentenceParagraphChunker(BaseChunker):
    """Mengemas paragraf utuh sampai `max_words`, tanpa overlap.

    Paragraf yang terlalu panjang dipecah per kalimat. Heading tidak pernah
    ditinggal di ujung chunk; ia ikut pindah bersama paragraf di bawahnya.
    """

    strategy = "paragraph"

    def __init__(self, max_words: int = 200) -> None:
        _check_sizes(max_words, 0)
        self.max_words = max_words

    def _page_spans(self, text: str) -> list[Span]:
        chunks: list[Span] = []
        current: list[TextBlock] = []

        def flush() -> None:
            if current:
                chunks.append((current[0].span[0], current[-1].span[1]))
                current.clear()

        for block in text_blocks(text):
            for unit in self._units(text, block):
                if current and _words_between(text, current[0].span, unit.span) > self.max_words:
                    carried: list[TextBlock] = []
                    while current and current[-1].kind == "heading":
                        carried.insert(0, current.pop())
                    flush()
                    current.extend(carried)
                    # Heading yang terbawa pun bisa tidak muat bersama unit penuh.
                    if current and _words_between(text, current[0].span, unit.span) > self.max_words:
                        flush()
                current.append(unit)
        flush()
        return chunks

    def _units(self, text: str, block: TextBlock) -> list[TextBlock]:
        if _count(text, block.span) <= self.max_words:
            return [block]
        return [
            TextBlock(block.kind, span)
            for span in _split_oversized(text, block.span, block.kind, self.max_words)
        ]


class RecursiveOverlapChunker(BaseChunker):
    """Pecah bertingkat dengan overlap antar-potongan.

    Teks dipecah pada batas terbesar yang masih perlu dipecah: bagian
    (heading), paragraf, kalimat, lalu kata. Potongan kecil yang bersebelahan
    digabung kembali, kemudian tiap chunk diperpanjang ke belakang hingga
    `overlap_words` kata. Total kata, termasuk overlap, tidak melebihi
    `max_words`.
    """

    strategy = "recursive"

    def __init__(self, max_words: int = 180, overlap_words: int = 35) -> None:
        _check_sizes(max_words, overlap_words)
        self.max_words = max_words
        self.overlap_words = overlap_words

    def _page_spans(self, text: str) -> list[Span]:
        blocks = text_blocks(text)
        if not blocks:
            return []
        budget = self.max_words - self.overlap_words
        whole = (blocks[0].span[0], blocks[-1].span[1])
        if _count(text, whole) <= self.max_words:
            return [whole]

        pieces: list[Span] = []
        for section in _sections(blocks):
            section_span = (section[0].span[0], section[-1].span[1])
            if _count(text, section_span) <= budget:
                pieces.append(section_span)
                continue
            units: list[Span] = []
            for block in section:
                if _count(text, block.span) <= budget:
                    units.append(block.span)
                else:
                    units.extend(_split_oversized(text, block.span, block.kind, budget))
            if section[0].kind == "heading" and len(units) > 1:
                # Satukan heading dengan isi pertamanya bila muat.
                joined = (units[0][0], units[1][1])
                if _count(text, joined) <= budget:
                    units[:2] = [joined]
            pieces.extend(_merge(text, units, budget))

        merged = _merge(text, pieces, budget)
        return [
            (self._overlap_start(text, merged[i - 1], span) if i else span[0], span[1])
            for i, span in enumerate(merged)
        ]

    def _overlap_start(self, text: str, previous: Span, current: Span) -> int:
        """Awal overlap: awal kalimat bila ada dalam jangkauan, selain itu awal kata."""
        if self.overlap_words == 0:
            return current[0]
        tail = _word_spans(text, previous)[-self.overlap_words :]
        earliest = tail[0][0]
        for start, _ in sentence_spans(text, previous):
            if start >= earliest:
                return start
        return earliest


def build_chunkers(config: TraceConfig | None = None) -> dict[str, BaseChunker]:
    config = config or TraceConfig()
    return {
        "fixed": FixedSizeChunker(config.fixed_chunk_size, config.fixed_overlap),
        "paragraph": SentenceParagraphChunker(config.paragraph_max_words),
        "recursive": RecursiveOverlapChunker(
            config.recursive_max_words, config.recursive_overlap_words
        ),
    }


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


def _check_sizes(size: int, overlap: int) -> None:
    if size < 1:
        raise ValueError("ukuran chunk harus minimal 1 kata")
    if not 0 <= overlap < size:
        raise ValueError("overlap harus >= 0 dan lebih kecil dari ukuran chunk")


def _word_spans(text: str, span: Span) -> list[Span]:
    return [m.span() for m in _WORD.finditer(text, *span)]


def _count(text: str, span: Span) -> int:
    return count_words(text[span[0] : span[1]])


def _words_between(text: str, first: Span, last: Span) -> int:
    return _count(text, (first[0], last[1]))


def _trim(text: str, start: int, end: int) -> Span | None:
    """Buang spasi di kedua ujung; None bila rentang hanya berisi spasi."""
    part = text[start:end]
    stripped = part.strip()
    if not stripped:
        return None
    start += len(part) - len(part.lstrip())
    return start, start + len(stripped)


def text_blocks(text: str) -> list[TextBlock]:
    """Pisahkan teks menjadi heading, paragraf, dan blok kode berpagar."""
    blocks: list[TextBlock] = []
    start: int | None = None
    fence: str | None = None

    def close(end: int, kind: str) -> None:
        nonlocal start
        if start is not None and (span := _trim(text, start, end)):
            blocks.append(TextBlock(kind, span))
        start = None

    position = 0
    for line in text.splitlines(keepends=True):
        line_end = position + len(line)
        marker = _FENCE.match(line)
        if fence is not None:
            if marker and marker.group(1) == fence:
                close(line_end, "code")
                fence = None
        elif marker:
            close(position, "text")
            start, fence = position, marker.group(1)
        elif _HEADING.match(line):
            close(position, "text")
            start = position
            close(line_end, "heading")
        elif not line.strip():
            close(position, "text")
        elif start is None:
            start = position
        position = line_end
    close(len(text), "code" if fence else "text")
    return blocks


def _sections(blocks: list[TextBlock]) -> Iterator[list[TextBlock]]:
    """Kelompokkan blok per heading; heading beruntun tetap satu bagian."""
    section: list[TextBlock] = []
    for block in blocks:
        if block.kind == "heading" and any(b.kind != "heading" for b in section):
            yield section
            section = []
        section.append(block)
    if section:
        yield section


def sentence_spans(text: str, span: Span | None = None) -> list[Span]:
    start, end = span or (0, len(text))
    sentences: list[Span] = []
    for match in _SENTENCE_BREAK.finditer(text, start, end):
        if _NOT_SENTENCE_END.search(text[start : match.start()]):
            continue
        if piece := _trim(text, start, match.end()):
            sentences.append(piece)
        start = match.end()
    if piece := _trim(text, start, end):
        sentences.append(piece)
    return sentences


def _split_oversized(text: str, span: Span, kind: str, limit: int) -> list[Span]:
    """Pecah blok yang melebihi batas: kalimat (atau baris kode), lalu kata."""
    if kind == "code":
        parts = [
            piece
            for m in re.finditer(r"[^\n]+", text[span[0] : span[1]])
            if (piece := _trim(text, span[0] + m.start(), span[0] + m.end()))
        ]
    else:
        parts = sentence_spans(text, span)

    units: list[Span] = []
    for part in parts:
        words = _word_spans(text, part)
        if len(words) <= limit:
            units.append(part)
            continue
        for i in range(0, len(words), limit):
            window = words[i : i + limit]
            units.append((window[0][0], window[-1][1]))
    return _merge(text, units, limit)


def _merge(text: str, spans: list[Span], limit: int) -> list[Span]:
    """Gabungkan rentang bersebelahan secara rakus selama masih dalam batas."""
    merged: list[Span] = []
    for span in spans:
        if merged and _words_between(text, merged[-1], span) <= limit:
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    return merged
