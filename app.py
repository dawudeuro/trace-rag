#!/usr/bin/env python3
"""Web Workbench TraceRAG: API REST dan antarmuka tiga tab."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from dataclasses import asdict

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, Conflict, HTTPException

from tracerag.config import TraceConfig
from tracerag.evaluation import LSA_ABLATION, load_eval_set, run_benchmark_matrix
from tracerag.generation import build_generator
from tracerag.ingestion import STRATEGIES
from tracerag.ingestion.pipeline import ingest_path
from tracerag.retrieval import (
    RETRIEVERS,
    BaseRetriever,
    KnowledgeMap,
    build_knowledge_map,
    build_retriever,
    chunks_from_rows,
)
from tracerag.storage import Storage

PORT = 5025
MAX_TOP_K = 20
MAX_QUESTION_LENGTH = 500

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; object-src 'none'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class IndexCache:
    """Menyimpan indeks di memori dan membuangnya saat isi korpus berubah."""

    def __init__(self, config: TraceConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._version: tuple[int, int] | None = None
        self._retrievers: dict[tuple[str, str], BaseRetriever] = {}
        self._maps: dict[str, KnowledgeMap] = {}

    def retriever(self, storage: Storage, name: str, strategy: str) -> BaseRetriever:
        with self._lock:
            return self._retriever(storage, name, strategy)

    def knowledge_map(self, storage: Storage, strategy: str) -> KnowledgeMap:
        with self._lock:
            semantic = self._retriever(storage, "semantic", strategy)
            if strategy not in self._maps:
                self._maps[strategy] = build_knowledge_map(
                    semantic.chunks, semantic.embeddings, random_state=self._config.random_state
                )
            return self._maps[strategy]

    def _retriever(self, storage: Storage, name: str, strategy: str) -> BaseRetriever:
        version = storage.corpus_version()
        if version != self._version:
            self._retrievers.clear()
            self._maps.clear()
            self._version = version
        key = (name, strategy)
        if key not in self._retrievers:
            chunks = chunks_from_rows(storage.get_chunks(strategy))
            if not chunks:
                raise Conflict("Korpus masih kosong. Muat ulang korpus terlebih dahulu.")
            self._retrievers[key] = build_retriever(name, chunks, self._config)
        return self._retrievers[key]


def json_body() -> dict:
    """Body objek JSON. Syarat Content-Type JSON juga menahan form lintas situs."""
    if not request.is_json:
        raise BadRequest("Kirim body JSON dengan Content-Type application/json.")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("Body harus berupa objek JSON.")
    return body


def choice(source: dict, name: str, allowed: tuple[str, ...], default: str) -> str:
    value = source.get(name, default)
    if value not in allowed:
        raise BadRequest(f"{name} harus salah satu dari: {', '.join(allowed)}.")
    return value


def top_k_from(source: dict, default: int) -> int:
    value = source.get("top_k", default)
    if type(value) is not int or not 1 <= value <= MAX_TOP_K:
        raise BadRequest(f"top_k harus bilangan bulat 1 sampai {MAX_TOP_K}.")
    return value


def group_runs(rows) -> list[dict]:
    """Kelompokkan baris `eval_runs` yang disimpan dalam satu benchmark."""
    batches: dict[tuple, dict] = {}
    for row in rows:
        key = (row["created_at"], row["run_name"], row["top_k"])
        batch = batches.setdefault(
            key, {"created_at": key[0], "run_name": key[1], "top_k": key[2], "runs": []}
        )
        run = {k: row[k] for k in row.keys() if k != "details_json"}
        run["answer_evidence_recall"] = json.loads(row["details_json"]).get(
            "answer_evidence_recall"
        )
        batch["runs"].append(run)
    for batch in batches.values():
        batch["runs"].sort(key=lambda r: (-r["mrr"], -r["recall_at_k"], r["id"]))
    return list(batches.values())


def create_app(config: TraceConfig | None = None) -> Flask:
    config = config or TraceConfig()
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=16 * 1024,
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],  # menahan DNS rebinding
    )
    app.json.sort_keys = False
    cache = IndexCache(config)
    generator = build_generator("extractive", config)
    write_lock = threading.Lock()

    @app.after_request
    def add_security_headers(response):
        for name, value in SECURITY_HEADERS.items():
            response.headers[name] = value
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        return jsonify(error=error.description), error.code

    @app.errorhandler(Exception)
    def unexpected_error(error: Exception):
        app.logger.exception("Kesalahan tak terduga di %s", request.path)
        return jsonify(error="Terjadi kesalahan di server. Lihat log untuk detailnya."), 500

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            retrievers=RETRIEVERS,
            strategies=STRATEGIES,
            config=config,
            max_length=MAX_QUESTION_LENGTH,
        )

    @app.get("/api/stats")
    def stats():
        with Storage(config.db_path) as storage:
            counts = storage.chunk_counts()
            return jsonify(
                documents=[
                    {
                        "doc_key": d["doc_key"],
                        "title": d["title"],
                        "file_type": d["file_type"],
                        "num_pages": d["num_pages"],
                        "chunks": {s: counts.get((d["doc_key"], s), 0) for s in STRATEGIES},
                    }
                    for d in storage.list_documents()
                ],
                strategies=[dict(row) for row in storage.strategy_stats()],
            )

    @app.post("/api/query")
    def query():
        body = json_body()
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise BadRequest("Tulis pertanyaan terlebih dahulu.")
        if len(question) > MAX_QUESTION_LENGTH:
            raise BadRequest(f"Pertanyaan maksimal {MAX_QUESTION_LENGTH} karakter.")
        question = question.strip()
        name = choice(body, "retriever", RETRIEVERS, config.default_retriever)
        strategy = choice(body, "strategy", STRATEGIES, config.default_strategy)
        top_k = top_k_from(body, config.top_k)

        with Storage(config.db_path) as storage:
            retriever = cache.retriever(storage, name, strategy)
        started = time.perf_counter()
        results = retriever.search(question, top_k)
        answer = generator.answer(question, results)
        latency_ms = (time.perf_counter() - started) * 1000
        return jsonify(
            question=question,
            retriever=name,
            strategy=strategy,
            top_k=top_k,
            latency_ms=latency_ms,
            answer=asdict(answer),
            results=[asdict(r) for r in results],
        )

    @app.get("/api/knowledge-map")
    def knowledge_map():
        strategy = choice(request.args, "strategy", STRATEGIES, config.default_strategy)
        with Storage(config.db_path) as storage:
            result = cache.knowledge_map(storage, strategy)
            texts = {r["id"]: r["text"] for r in storage.get_chunks(strategy)}
        points = [{**asdict(p), "text": texts.get(p.chunk_id, p.snippet)} for p in result.points]
        return jsonify(
            strategy=strategy,
            explained_variance=result.explained_variance,
            clusters=result.cluster_labels,
            points=points,
        )

    @app.get("/api/eval/runs")
    def eval_runs():
        with Storage(config.db_path) as storage:
            return jsonify(batches=group_runs(storage.list_eval_runs(limit=300)))

    @app.post("/api/eval/run")
    def eval_run():
        body = json_body()
        top_k = top_k_from(body, config.top_k)
        ablation = body.get("ablation", False)
        if not isinstance(ablation, bool):
            raise BadRequest("ablation harus true atau false.")
        if not write_lock.acquire(blocking=False):
            raise Conflict("Proses lain masih berjalan. Coba lagi sebentar.")
        try:
            with Storage(config.db_path) as storage:
                if not storage.list_documents():
                    raise Conflict("Korpus masih kosong. Muat ulang korpus terlebih dahulu.")
                runs = run_benchmark_matrix(
                    storage,
                    load_eval_set(config.golden_set),
                    config,
                    lsa_components=LSA_ABLATION if ablation else [config.lsa_components],
                    top_k=top_k,
                )
                return jsonify(batch=group_runs(storage.list_eval_runs(limit=len(runs)))[0]), 201
        finally:
            write_lock.release()

    @app.post("/api/ingest")
    def ingest():
        # Lokasi korpus tidak bisa dipilih klien, agar file lain tidak terbaca lewat API.
        json_body()
        if not write_lock.acquire(blocking=False):
            raise Conflict("Proses lain masih berjalan. Coba lagi sebentar.")
        try:
            with Storage(config.db_path) as storage:
                results = ingest_path(config.corpus_dir, storage, config)
        finally:
            write_lock.release()
        totals = Counter(r.status for r in results)
        return jsonify(
            totals={s: totals[s] for s in ("new", "updated", "unchanged", "failed")},
            files=[{"filename": r.filename, "status": r.status} for r in results],
        )

    return app


def main() -> None:
    config = TraceConfig()
    with Storage(config.db_path) as storage:
        if not storage.list_documents():
            ingest_path(config.corpus_dir, storage, config)
    create_app(config).run(host="127.0.0.1", port=PORT)


if __name__ == "__main__":
    main()
