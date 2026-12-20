"""Menjalankan benchmark retriever x strategi chunking dan menyusun laporan."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from ..config import TraceConfig
from ..generation import build_generator
from ..generation.generator import BaseGenerator
from ..ingestion import STRATEGIES
from ..retrieval import RETRIEVERS, BaseRetriever, Chunk, build_retriever, chunks_from_rows
from ..storage import Storage
from .dataset import DatasetError, EvalSet, locate, rebuild_pages
from .metrics import answer_evidence_recall, evaluate_ranking, mean

LSA_ABLATION = (8, 12, 20)
NOT_MEASURED = "belum diukur"


@dataclass(frozen=True)
class EvalRun:
    run_name: str
    retriever_type: str
    chunk_strategy: str
    lsa_components: int | None  # None untuk BM25
    top_k: int
    precision_at_k: float
    recall_at_k: float
    doc_recall_at_k: float
    mrr: float
    rejection_rate: float | None
    false_refusal_rate: float | None
    avg_groundedness: float | None
    avg_latency_ms: float
    details: dict


def run_benchmark(
    retriever: BaseRetriever,
    eval_set: EvalSet,
    strategy: str,
    top_k: int,
    lsa_components: int | None = None,
    run_name: str | None = None,
    generator: BaseGenerator | None = None,
) -> EvalRun:
    """Ukur satu konfigurasi. Latensi hanya mencakup pencarian, bukan pembuatan indeks.

    Tanpa `generator`, metrik penolakan dan groundedness bernilai None.
    """
    if not eval_set.answerable:
        raise DatasetError("Set soal tidak memuat soal answerable")
    pages = rebuild_pages(retriever.chunks)
    retriever.search(eval_set.questions[0].question, top_k)  # pemanasan

    latencies, scored, details = [], [], []
    refusals: dict[bool, list[bool]] = {True: [], False: []}  # kunci: answerable
    groundedness, answer_evidence = [], []
    for question in eval_set.questions:
        started = time.perf_counter()
        results = retriever.search(question.question, top_k)
        latencies.append((time.perf_counter() - started) * 1000)
        entry = {
            "id": question.id,
            "style": question.style,
            "chunk_ids": [r.chunk_id for r in results],
        }
        if question.answerable:
            spans = [locate(e, pages) for e in question.evidence]
            metrics = evaluate_ranking(results, spans, top_k)
            scored.append(metrics)
            entry["relevant_ranks"] = metrics.relevant_ranks
            entry["recall"] = metrics.recall_at_k
        if generator is not None:
            answer = generator.answer(question.question, results)
            refusals[question.answerable].append(answer.is_refusal)
            entry["refused"] = answer.is_refusal
            if question.answerable and answer.groundedness:
                groundedness.append(answer.groundedness.score)
                entry["answer_evidence"] = answer_evidence_recall(answer.text, question.evidence)
                answer_evidence.append(entry["answer_evidence"])
        details.append(entry)

    return EvalRun(
        run_name=run_name or eval_set.name,
        retriever_type=retriever.name,
        chunk_strategy=strategy,
        lsa_components=None if retriever.name == "bm25" else lsa_components,
        top_k=top_k,
        precision_at_k=mean([m.precision_at_k for m in scored]),
        recall_at_k=mean([m.recall_at_k for m in scored]),
        doc_recall_at_k=mean([m.doc_recall_at_k for m in scored]),
        mrr=mean([m.reciprocal_rank for m in scored]),
        rejection_rate=_mean_or_none(refusals[False]),
        false_refusal_rate=_mean_or_none(refusals[True]),
        avg_groundedness=_mean_or_none(groundedness),
        avg_latency_ms=mean(latencies),
        details={
            "eval_set": eval_set.name,
            "answer_evidence_recall": _mean_or_none(answer_evidence),
            "questions": details,
        },
    )


def run_benchmark_matrix(
    storage: Storage,
    eval_set: EvalSet,
    config: TraceConfig | None = None,
    retrievers: Sequence[str] = RETRIEVERS,
    strategies: Sequence[str] = STRATEGIES,
    lsa_components: Iterable[int] = LSA_ABLATION,
    top_k: int | None = None,
    run_name: str | None = None,
) -> list[EvalRun]:
    """Jalankan semua kombinasi dan simpan tiap hasil ke `eval_runs`.

    BM25 tidak memakai LSA, jadi hanya dijalankan sekali per strategi.
    """
    config = config or TraceConfig()
    top_k = top_k or config.top_k
    components = sorted(set(lsa_components))
    generator = build_generator("extractive", config)
    runs = []
    for strategy in strategies:
        chunks: list[Chunk] = chunks_from_rows(storage.get_chunks(strategy))
        for name in retrievers:
            for n in [None] if name == "bm25" else components:
                setup = config if n is None else replace(config, lsa_components=n)
                retriever = build_retriever(name, chunks, setup)
                runs.append(
                    run_benchmark(retriever, eval_set, strategy, top_k, n, run_name, generator)
                )
    storage.save_eval_runs(runs)
    return runs


def _mean_or_none(values: Sequence[float]) -> float | None:
    return mean(values) if values else None


def _optional(value: float | None) -> str:
    return NOT_MEASURED if value is None else f"{value:.3f}"


def _row(run: EvalRun) -> list[str]:
    return [
        run.retriever_type,
        run.chunk_strategy,
        "-" if run.lsa_components is None else str(run.lsa_components),
        f"{run.recall_at_k:.3f}",
        f"{run.mrr:.3f}",
        f"{run.precision_at_k:.3f}",
        f"{run.doc_recall_at_k:.3f}",
        _optional(run.rejection_rate),
        _optional(run.false_refusal_rate),
        _optional(run.avg_groundedness),
        _optional(run.details["answer_evidence_recall"]),
        f"{run.avg_latency_ms:.2f}",
    ]


def format_report(runs: Sequence[EvalRun], eval_set: EvalSet, default_lsa: int = 12) -> str:
    """Laporan Markdown: tabel utama, lalu ablation LSA bila ada."""
    if not runs:
        return "Tidak ada hasil benchmark."
    k = runs[0].top_k
    header = [
        "retriever", "chunking", "LSA", f"Recall@{k}", "MRR", f"Precision@{k}",
        f"Doc Recall@{k}", "Rejection", "False refusal", "Groundedness", "Bukti di jawaban",
        "Latensi (ms)",
    ]  # fmt: skip

    def table(selected: Sequence[EvalRun]) -> list[str]:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(_row(r)) + " |" for r in selected]
        return lines

    values = {r.lsa_components for r in runs} - {None}
    shown = default_lsa if default_lsa in values else min(values, default=None)
    main = [r for r in runs if r.lsa_components in (None, shown)]
    main.sort(key=lambda r: (-r.mrr, -r.recall_at_k))
    lines = [
        f"Set soal: {eval_set.name} ({len(eval_set.answerable)} answerable, "
        f"{len(eval_set.unanswerable)} unanswerable)",
        "",
        *table(main),
        "",
        f"Catatan: satu soal biasanya hanya punya 1-2 chunk relevan, jadi Precision@{k} wajar "
        "rendah. Bandingkan antarbaris, jangan dibaca sebagai nilai mutlak.",
        "Groundedness mengukur dukungan kata pada mode ekstraktif. Kalimatnya disalin dari "
        "sumber, jadi nilainya mendekati 1 secara bawaan. Ketepatan jawaban dilihat dari kolom "
        "Bukti di jawaban: porsi bukti yang muncul pada soal yang tidak ditolak.",
    ]
    if len(values) > 1:
        ablation = [r for r in runs if r.lsa_components is not None]
        ablation.sort(key=lambda r: (r.retriever_type, r.chunk_strategy, r.lsa_components))
        lines += ["", "Ablation jumlah komponen LSA", "", *table(ablation)]
    return "\n".join(lines)
