"""Uji Fase 5: endpoint API, validasi, keamanan, dan cache indeks."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as web  # noqa: E402
from tracerag.config import TraceConfig  # noqa: E402


class WebCase(unittest.TestCase):
    ingest_first = True

    def setUp(self) -> None:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        self.corpus = folder / "corpus"
        shutil.copytree(TraceConfig().corpus_dir, self.corpus)
        config = replace(TraceConfig(), db_path=folder / "uji.db", corpus_dir=self.corpus)
        self.app = web.create_app(config)
        self.client = self.app.test_client()
        if self.ingest_first:
            self.assertEqual(self.client.post("/api/ingest", json={}).status_code, 200)

    def query(self, **body):
        return self.client.post("/api/query", json={"question": "Apa itu GIL?", **body})


class ApiTests(WebCase):
    def test_page_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('lang="id"', response.text)
        self.assertEqual(response.text.count('role="tabpanel"'), 3)

    def test_stats(self):
        data = self.client.get("/api/stats").json
        self.assertEqual(len(data["documents"]), 7)
        self.assertEqual(
            {s["strategy"]: s["chunks"] for s in data["strategies"]},
            {s: sum(d["chunks"][s] for d in data["documents"]) for s in web.STRATEGIES},
        )

    def test_query_answers_with_traceable_claims(self):
        data = self.query(top_k=3).json
        self.assertFalse(data["answer"]["is_refusal"])
        self.assertLessEqual(len(data["results"]), 3)
        ids = {r["chunk_id"] for r in data["results"]}
        self.assertTrue(data["answer"]["claims"])
        self.assertTrue(all(c["chunk_id"] in ids for c in data["answer"]["claims"]))
        self.assertGreater(data["latency_ms"], 0)

    def test_out_of_corpus_question_is_refused(self):
        data = self.client.post("/api/query", json={"question": "Resep rendang empuk?"}).json
        self.assertTrue(data["answer"]["is_refusal"])

    def test_knowledge_map_matches_query_chunks(self):
        for strategy in web.STRATEGIES:
            data = self.client.get(f"/api/knowledge-map?strategy={strategy}").json
            ids = {p["chunk_id"] for p in data["points"]}
            self.assertTrue({r["chunk_id"] for r in self.query(strategy=strategy).json["results"]} <= ids)
            self.assertTrue(all(p["cluster_id"] < len(data["clusters"]) for p in data["points"]))

    def test_benchmark_is_stored_and_grouped(self):
        self.assertEqual(self.client.get("/api/eval/runs").json, {"batches": []})
        created = self.client.post("/api/eval/run", json={"top_k": 3})
        self.assertEqual(created.status_code, 201)
        batches = self.client.get("/api/eval/runs").json["batches"]
        self.assertEqual(batches, [created.json["batch"]])
        self.assertEqual((batches[0]["top_k"], len(batches[0]["runs"])), (3, 9))
        mrr = [r["mrr"] for r in batches[0]["runs"]]
        self.assertEqual(mrr, sorted(mrr, reverse=True))

    def test_ingest_is_idempotent(self):
        totals = self.client.post("/api/ingest", json={}).json["totals"]
        self.assertEqual(totals, {"new": 0, "updated": 0, "unchanged": 7, "failed": 0})


class ValidationTests(WebCase):
    def test_bad_input_returns_json_400(self):
        bodies = [
            {"question": ""}, {"question": "  "}, {"question": 5}, {"question": "x" * 501},
            {"retriever": "dense"}, {"strategy": "x' OR 1=1 --"}, {"strategy": ["fixed"]},
            {"top_k": 0}, {"top_k": 21}, {"top_k": "5"}, {"top_k": True}, {"top_k": 2.5},
        ]  # fmt: skip
        for body in bodies:
            with self.subTest(body):
                response = self.query(**body)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.json["error"])
        self.assertEqual(self.client.get("/api/knowledge-map?strategy=x").status_code, 400)
        self.assertEqual(self.client.post("/api/eval/run", json={"ablation": 1}).status_code, 400)

    def test_non_json_posts_are_rejected(self):
        for path in ("/api/query", "/api/ingest", "/api/eval/run"):
            with self.subTest(path):
                self.assertEqual(self.client.post(path, data={"question": "x"}).status_code, 400)
                self.assertEqual(self.client.post(path, json=[1]).status_code, 400)
                self.assertEqual(self.client.get(path).status_code, 405)

    def test_oversized_body_and_foreign_host(self):
        self.assertEqual(self.query(question="x" * 20_000).status_code, 413)
        response = self.client.get("/api/stats", headers={"Host": "evil.example"})
        self.assertEqual(response.status_code, 400)

    def test_security_headers(self):
        for path in ("/", "/api/stats", "/tidak-ada"):
            headers = self.client.get(path).headers
            self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_unexpected_errors_hide_details(self):
        with (
            mock.patch.object(web, "chunks_from_rows", side_effect=RuntimeError("rahasia internal")),
            self.assertLogs(self.app.logger, "ERROR"),
        ):
            response = self.query()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("rahasia", response.text)


class CacheTests(WebCase):
    def test_index_is_reused_until_corpus_changes(self):
        with mock.patch.object(web, "build_retriever", wraps=web.build_retriever) as build:
            self.query()
            self.query(question="Apa itu deque?")
            self.assertEqual(build.call_count, 1)
            (self.corpus / "baru.md").write_text("# Zirkonium\n\nZirkonium adalah logam tahan korosi.")
            self.client.post("/api/ingest", json={})
            data = self.query(question="Apa itu zirkonium?").json
            self.assertEqual(build.call_count, 2)
        self.assertEqual(data["results"][0]["doc_key"], "baru.md")


class EmptyCorpusTests(WebCase):
    ingest_first = False

    def test_empty_database_is_explained(self):
        self.assertEqual(self.client.get("/api/stats").json["documents"], [])
        for response in (
            self.query(),
            self.client.get("/api/knowledge-map"),
            self.client.post("/api/eval/run", json={}),
        ):
            self.assertEqual(response.status_code, 409)
            self.assertIn("Korpus masih kosong", response.json["error"])


if __name__ == "__main__":
    unittest.main()
