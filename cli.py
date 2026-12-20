#!/usr/bin/env python3
"""Antarmuka baris perintah TraceRAG."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from tracerag.config import TraceConfig
from tracerag.evaluation import (
    LSA_ABLATION,
    DatasetError,
    format_report,
    load_eval_set,
    run_benchmark_matrix,
)
from tracerag.generation import GenerationError, build_generator, calibrate
from tracerag.ingestion import STRATEGIES, DocumentLoadError
from tracerag.ingestion.pipeline import ingest_path
from tracerag.retrieval import RETRIEVERS, Chunk, build_retriever, chunks_from_rows
from tracerag.retrieval.tokenizer import content_tokens
from tracerag.storage import Storage

MAX_TOP_K = 20

STATUS_LABELS = {
    "new": "baru",
    "updated": "diperbarui",
    "unchanged": "tidak berubah",
    "failed": "gagal",
}


class CliError(Exception):
    """Kesalahan penggunaan yang cukup dijelaskan dengan satu kalimat."""


def print_table(headers: list[str], rows: list[list[object]]) -> None:
    """Tabel teks; kolom pertama rata kiri, sisanya rata kanan."""
    cells = [headers, *[[str(c) for c in row] for row in rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for index, row in enumerate(cells):
        first, *rest = row
        print("  ".join([first.ljust(widths[0]), *(c.rjust(w) for c, w in zip(rest, widths[1:]))]))
        if index == 0:
            print("  ".join("-" * w for w in widths))


def cmd_ingest(args: argparse.Namespace) -> int:
    with Storage(args.db) as storage:
        results = ingest_path(args.path, storage, force=args.force)
    if not results:
        print(f"Tidak ada dokumen .pdf, .md, atau .txt di {args.path}", file=sys.stderr)
        return 1
    for result in results:
        suffix = f": {result.detail}" if result.detail else ""
        print(f"[{STATUS_LABELS[result.status]}] {result.filename}{suffix}")
    totals = Counter(r.status for r in results)
    print("\n" + ", ".join(f"{totals[s]} {label}" for s, label in STATUS_LABELS.items()))
    return 1 if totals["failed"] else 0


def open_existing(db_path: Path) -> Storage:
    if not db_path.is_file():
        raise CliError("Database belum ada. Jalankan `cli.py ingest` terlebih dahulu.")
    return Storage(db_path)


def load_chunks(storage: Storage, strategy: str) -> list[Chunk]:
    chunks = chunks_from_rows(storage.get_chunks(strategy))
    if not chunks:
        raise CliError("Database masih kosong. Jalankan `cli.py ingest` terlebih dahulu.")
    return chunks


def cmd_stats(args: argparse.Namespace) -> int:
    with open_existing(args.db) as storage:
        documents = storage.list_documents()
        counts = storage.chunk_counts()
        strategies = storage.strategy_stats()

    print(f"Dokumen: {len(documents)}\n")
    print_table(
        ["doc_key", "tipe", "hlm", *STRATEGIES],
        [
            [d["doc_key"], d["file_type"], d["num_pages"]]
            + [counts.get((d["doc_key"], s), 0) for s in STRATEGIES]
            for d in documents
        ],
    )
    print("\nChunk per strategi (ukuran dalam kata)\n")
    print_table(
        ["strategi", "chunk", "min", "rata-rata", "maks", "total kata"],
        [
            [
                s["strategy"],
                s["chunks"],
                s["min_words"],
                f"{s['avg_words']:.1f}",
                s["max_words"],
                s["total_words"],
            ]
            for s in strategies
        ],
    )
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    with open_existing(args.db) as storage:
        chunks = load_chunks(storage, args.strategy)
    config = replace(TraceConfig(), lsa_components=args.lsa_components)
    results = build_retriever(args.retriever, chunks, config).search(args.question, args.top_k)

    print(f"Pertanyaan: {args.question}")
    print(f"Retriever: {args.retriever} | chunking: {args.strategy} | top-k: {args.top_k}\n")
    if not results:
        print("Tidak ada chunk yang cocok.")
        return 0

    def scored(score: float | None, rank: int | None) -> str:
        return "-" if score is None else f"{score:.3f} (#{rank})"

    print_table(
        ["sumber", "skor", "bm25", "semantic", "cakupan", "chunk"],
        [
            [
                f"{n}. [{r.doc_key}, p.{r.page_num}]",
                f"{r.score:.4f}",
                scored(r.bm25_score, r.bm25_rank),
                scored(r.semantic_score, r.semantic_rank),
                f"{r.query_term_coverage:.0%}",
                r.chunk_id,
            ]
            for n, r in enumerate(results, start=1)
        ],
    )
    for n, r in enumerate(results, start=1):
        print(f"\n{n}. kata cocok: {', '.join(r.matched_terms) or '-'}")
        print(f"   {excerpt(r.text, r.matched_terms)}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    eval_set = load_eval_set(args.eval_set)
    with open_existing(args.db) as storage:
        load_chunks(storage, STRATEGIES[0])
        runs = run_benchmark_matrix(
            storage,
            eval_set,
            lsa_components=args.lsa_components,
            top_k=args.top_k,
            run_name=args.name,
        )
    print(format_report(runs, eval_set, TraceConfig().lsa_components))
    print(f"\n{len(runs)} hasil disimpan ke eval_runs.")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    config = replace(TraceConfig(), lsa_components=args.lsa_components)
    generator = build_generator(args.mode, config)
    with open_existing(args.db) as storage:
        chunks = load_chunks(storage, args.strategy)
    results = build_retriever(args.retriever, chunks, config).search(args.question, args.top_k)
    answer = generator.answer(args.question, results)

    print(f"Pertanyaan: {args.question}\n\n{answer.text}\n")
    if answer.is_refusal:
        print(f"Ditolak: {answer.refusal_reason}")
    elif answer.groundedness:
        g = answer.groundedness
        print(
            f"Groundedness: {g.score:.2f} (sitasi {g.citation_coverage:.0%}, "
            f"dukungan kata {g.lexical_support:.0%}) | mode: {answer.mode}"
        )
    if answer.notice:
        print(answer.notice, file=sys.stderr)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    eval_set = load_eval_set(args.eval_set)
    with open_existing(args.db) as storage:
        retrievers = [build_retriever("hybrid", load_chunks(storage, s)) for s in STRATEGIES]
    result = calibrate(retrievers, eval_set, TraceConfig().top_k)
    print(f"Set kalibrasi: {eval_set.name} x {len(STRATEGIES)} strategi = {result.samples} sampel")
    print(f"  min_term_coverage  = {result.policy.min_term_coverage}")
    print(f"  min_semantic_score = {result.policy.min_semantic_score}")
    print(f"  min_bm25_score     = {result.policy.min_bm25_score}")
    print(f"Rejection rate {result.rejection_rate:.3f}, false refusal {result.false_refusal_rate:.3f}")
    print("Salin nilai ini ke TraceConfig bila korpus atau tokenizer berubah.")
    return 0


def excerpt(text: str, terms: list[str], words: int = 30) -> str:
    """Cuplikan di sekitar bagian yang paling banyak memuat kata cocok."""
    tokens = text.split()
    hits = [bool(set(content_tokens(t)) & set(terms)) for t in tokens]
    start = max(range(max(1, len(tokens) - words + 1)), key=lambda i: sum(hits[i : i + words]))
    end = start + words
    return ("… " if start else "") + " ".join(tokens[start:end]) + (" …" if end < len(tokens) else "")


def bounded_int(low: int, high: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        number = int(value)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"harus antara {low} dan {high}")
        return number

    parse.__name__ = "bilangan bulat"
    return parse


def build_parser() -> argparse.ArgumentParser:
    config = TraceConfig()
    parser = argparse.ArgumentParser(prog="cli.py", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=config.db_path, help="lokasi database SQLite")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser(
        "ingest", parents=[common], help="muat dokumen ke database (aman diulang)"
    )
    ingest.add_argument(
        "path", nargs="?", type=Path, default=config.corpus_dir, help="file atau folder dokumen"
    )
    ingest.add_argument(
        "--force",
        action="store_true",
        help="bangun ulang chunk walau isi file sama (setelah mengubah parameter chunking)",
    )
    ingest.set_defaults(handler=cmd_ingest)

    stats = commands.add_parser("stats", parents=[common], help="ringkasan dokumen dan chunk")
    stats.set_defaults(handler=cmd_stats)

    search = argparse.ArgumentParser(add_help=False)
    search.add_argument("--retriever", choices=RETRIEVERS, default=config.default_retriever)
    search.add_argument("--strategy", choices=STRATEGIES, default=config.default_strategy)
    search.add_argument("--top-k", type=bounded_int(1, MAX_TOP_K), default=config.top_k)
    search.add_argument(
        "--lsa-components", type=bounded_int(1, 300), default=config.lsa_components
    )

    query = commands.add_parser(
        "query", parents=[common, search], help="cari chunk relevan beserta rincian skor"
    )
    query.add_argument("question", help="pertanyaan")
    query.set_defaults(handler=cmd_query)

    ask = commands.add_parser(
        "ask", parents=[common, search], help="jawab pertanyaan dengan sitasi halaman"
    )
    ask.add_argument("question", help="pertanyaan")
    ask.add_argument(
        "--mode",
        choices=("extractive", "gemini"),
        default="extractive",
        help="gemini mengirim pertanyaan dan chunk ke Google; perlu GEMINI_API_KEY",
    )
    ask.set_defaults(handler=cmd_ask)

    calibration = commands.add_parser(
        "calibrate", parents=[common], help="hitung ambang penolakan dari set kalibrasi"
    )
    calibration.add_argument("--eval-set", type=Path, default=config.calibration_set)
    calibration.set_defaults(handler=cmd_calibrate)

    evaluate = commands.add_parser(
        "eval", parents=[common], help="benchmark semua retriever dan strategi chunking"
    )
    evaluate.add_argument("--eval-set", type=Path, default=config.golden_set)
    evaluate.add_argument("--top-k", type=bounded_int(1, MAX_TOP_K), default=config.top_k)
    evaluate.add_argument(
        "--lsa-components",
        type=bounded_int(1, 300),
        nargs="+",
        default=list(LSA_ABLATION),
        help="nilai yang dibandingkan dalam ablation",
    )
    evaluate.add_argument("--name", help="nama run di riwayat (bawaan: nama set soal)")
    evaluate.set_defaults(handler=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (CliError, DatasetError, DocumentLoadError, GenerationError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
