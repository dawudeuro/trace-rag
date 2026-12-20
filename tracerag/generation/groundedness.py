"""Skor groundedness: seberapa jauh jawaban didukung oleh chunk yang dikutipnya."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..ingestion.chunker import sentence_spans
from ..retrieval.base import RetrievalResult
from ..retrieval.tokenizer import content_tokens

CITATION = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]")
# Satu atau beberapa sitasi berurutan, dengan titik penutup opsional.
_CITATION_GROUP = re.compile(rf"(?:\s*{CITATION.pattern})+\s*[.;]?")


@dataclass(frozen=True)
class GroundednessReport:
    score: float  # rata-rata dukungan per kalimat; kalimat tanpa sitasi valid bernilai 0
    citation_coverage: float  # porsi kalimat yang punya sitasi valid
    lexical_support: float  # rata-rata dukungan kata pada kalimat bersitasi valid


def format_citation(doc_key: str, page_num: int) -> str:
    return f"[{doc_key}, p.{page_num}]"


def split_claims(answer: str) -> list[tuple[str, list[tuple[str, int]]]]:
    """Pasangkan tiap kalimat dengan sitasi yang menempel tepat di akhirnya."""
    claims: list[tuple[str, list[tuple[str, int]]]] = []
    position = 0
    for group in _CITATION_GROUP.finditer(answer):
        sentences = _sentences(answer[position : group.start()])
        claims += [(s, []) for s in sentences[:-1]]
        if sentences:
            citations = [(m[1].strip(), int(m[2])) for m in CITATION.finditer(group.group())]
            claims.append((sentences[-1], citations))
        position = group.end()
    claims += [(s, []) for s in _sentences(answer[position:])]
    return claims


def score_groundedness(answer: str, sources: Sequence[RetrievalResult]) -> GroundednessReport:
    """Ukur dukungan leksikal, bukan kebenaran makna.

    Sitasi hanya valid bila menunjuk halaman yang benar-benar diambil. Skor ini
    tidak dapat mendeteksi kalimat yang memakai kata sumber dengan arti terbalik.
    """
    terms: dict[tuple[str, int], set[str]] = {}
    for source in sources:
        terms.setdefault((source.doc_key, source.page_num), set()).update(
            content_tokens(source.text)
        )

    supports, cited = [], []
    for sentence, citations in split_claims(answer):
        valid = [c for c in citations if c in terms]
        words = set(content_tokens(sentence))
        if not words:
            continue
        if not valid:
            supports.append(0.0)
            continue
        available = set().union(*(terms[c] for c in valid))
        supports.append(len(words & available) / len(words))
        cited.append(supports[-1])
    if not supports:
        return GroundednessReport(0.0, 0.0, 0.0)
    return GroundednessReport(
        score=sum(supports) / len(supports),
        citation_coverage=len(cited) / len(supports),
        lexical_support=sum(cited) / len(cited) if cited else 0.0,
    )


def _sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in sentence_spans(text)]
