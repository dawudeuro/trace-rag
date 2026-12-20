"""Uji Fase 4: penolakan, jawaban ekstraktif, groundedness, kalibrasi, Gemini tiruan."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from tracerag.config import TraceConfig  # noqa: E402
from tracerag.evaluation import load_eval_set, run_benchmark_matrix  # noqa: E402
from tracerag.generation import (  # noqa: E402
    REFUSAL_MESSAGE,
    GeminiAdapter,
    GenerationError,
    RefusalPolicy,
    build_generator,
    calibrate,
    score_groundedness,
)
from tracerag.ingestion import STRATEGIES  # noqa: E402
from tracerag.ingestion.pipeline import ingest_path  # noqa: E402
from tracerag.retrieval import (  # noqa: E402
    RETRIEVERS,
    RetrievalResult,
    build_retriever,
    chunks_from_rows,
)
from tracerag.storage import Storage  # noqa: E402

CONFIG = TraceConfig()


def result(text="", coverage=1.0, semantic=0.9, bm25=9.0, doc="a.md", page=1) -> RetrievalResult:
    return RetrievalResult(
        1, doc, page, 0, len(text), text, 0.03, bm25, semantic, 1, 1, [], coverage
    )


class RefusalPolicyTests(unittest.TestCase):
    def test_rule(self):
        policy = RefusalPolicy(0.4, 0.8, 4.0)
        cases = [
            ("semuanya kuat", result(), False),
            ("coverage rendah mengalahkan semantic tinggi", result(coverage=0.3, semantic=0.99), True),
            ("semantic dan bm25 lemah", result(semantic=0.5, bm25=1.0), True),
            ("hanya semantic lemah", result(semantic=0.5), False),
            ("hanya bm25 lemah", result(bm25=1.0), False),
            ("bm25 saja, kuat", result(semantic=None), False),
            ("bm25 saja, lemah", result(semantic=None, bm25=1.0), True),
            ("semantic saja, kuat", result(bm25=None), False),
        ]
        for name, top, refused in cases:
            with self.subTest(name):
                self.assertEqual(policy.refusal_reason([top]) is not None, refused)
        self.assertIsNotNone(policy.refusal_reason([]))


class GroundednessTests(unittest.TestCase):
    sources = [result("BM25 memakai parameter k1.", doc="a.md"), result("Kucing tidur.", doc="b.pdf", page=2)]

    def test_supported_answer_scores_one(self):
        report = score_groundedness(
            "BM25 memakai parameter k1. [a.md, p.1] Kucing tidur [b.pdf, p.2].", self.sources
        )
        self.assertEqual((report.score, report.citation_coverage), (1.0, 1.0))

    def test_bad_answers_are_penalized(self):
        cases = {
            "tanpa sitasi": ("BM25 memakai parameter k1.", 0.0),
            "halaman tidak diambil": ("BM25 memakai parameter k1. [a.md, p.9]", 0.0),
            "sumber salah": ("BM25 memakai parameter k1. [b.pdf, p.2]", 0.0),
            "satu dari dua kalimat bersitasi": ("Naga terbang. Kucing tidur. [b.pdf, p.2]", 0.5),
            "separuh kata didukung": ("Kucing terbang. [b.pdf, p.2]", 0.5),
            "kosong": ("", 0.0),
        }
        for name, (answer, expected) in cases.items():
            with self.subTest(name):
                self.assertAlmostEqual(score_groundedness(answer, self.sources).score, expected)


class CorpusCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.storage = Storage(":memory:")
        cls.addClassCleanup(cls.storage.close)
        ingest_path(CONFIG.corpus_dir, cls.storage)
        cls.chunks = {s: chunks_from_rows(cls.storage.get_chunks(s)) for s in STRATEGIES}

    def ask(self, question, retriever="hybrid", strategy="recursive", generator=None):
        results = build_retriever(retriever, self.chunks[strategy]).search(question, 5)
        return (generator or build_generator()).answer(question, results), results


class ExtractiveTests(CorpusCase):
    def test_answers_cite_retrieved_pages_with_source_sentences(self):
        for strategy in STRATEGIES:
            for retriever in ("bm25", "hybrid"):
                with self.subTest(strategy=strategy, retriever=retriever):
                    answer, results = self.ask(
                        "Mengapa collections.deque lebih baik daripada list untuk antrean?",
                        retriever,
                        strategy,
                    )
                    self.assertFalse(answer.is_refusal)
                    self.assertIn("popleft", answer.text)
                    self.assertIn("[07_python_performance_guide.pdf, p.2]", answer.text)
                    self.assertTrue(1 <= len(answer.claims) <= 3)
                    by_id = {r.chunk_id: " ".join(r.text.replace("**", "").split()) for r in results}
                    for claim in answer.claims:
                        self.assertIn(claim.text, by_id[claim.chunk_id])
                    self.assertGreater(answer.groundedness.score, 0.95)

    def test_claims_are_distinct(self):
        answer, _ = self.ask("Apa fungsi parameter k1 dan b pada BM25?")
        texts = [c.text for c in answer.claims]
        self.assertEqual(len(texts), len(set(texts)))

    def test_rare_question_words_outweigh_common_topic_words(self):
        text = (
            "SQLite menyimpan page di file. SQLite membaca page dari file. "
            "SQLite menulis page ke file. Ukuran standar adalah 4096 byte."
        )
        answer = build_generator().answer("Berapa ukuran page SQLite?", [result(text)])
        self.assertEqual(answer.claims[0].text, "Ukuran standar adalah 4096 byte.")

    def test_out_of_corpus_questions_are_refused(self):
        for question in ("Bagaimana cara memasak nasi goreng?", "zzz", "apa yang itu?"):
            for retriever in RETRIEVERS:
                with self.subTest(question=question, retriever=retriever):
                    answer, _ = self.ask(question, retriever)
                    self.assertTrue(answer.is_refusal)
                    self.assertEqual(answer.text, REFUSAL_MESSAGE)
                    self.assertTrue(answer.refusal_reason)
                    self.assertEqual(answer.claims, [])


class CalibrationTests(CorpusCase):
    def test_config_matches_calibration_set(self):
        retrievers = [build_retriever("hybrid", self.chunks[s]) for s in STRATEGIES]
        outcome = calibrate(retrievers, load_eval_set(CONFIG.calibration_set))
        self.assertEqual(outcome.policy, RefusalPolicy.from_config(CONFIG))
        self.assertEqual(outcome.samples, 30)

    def test_benchmark_fills_generation_metrics(self):
        golden = load_eval_set(CONFIG.golden_set)
        for run in run_benchmark_matrix(self.storage, golden, lsa_components=[12]):
            for value in (run.rejection_rate, run.false_refusal_rate, run.avg_groundedness):
                self.assertTrue(0 <= value <= 1)
            flags = [q["refused"] for q in run.details["questions"] if q["style"] == "unanswerable"]
            self.assertAlmostEqual(run.rejection_rate, sum(flags) / len(golden.unanswerable))


class GeminiTests(CorpusCase):
    question = "Berapa ukuran page bawaan SQLite?"
    policy = RefusalPolicy.from_config(CONFIG)

    def adapter(self, reply):
        self.requests = []

        def send(request, timeout):
            self.requests.append(request)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return GeminiAdapter(self.policy, "kunci-rahasia", send=send)

    @staticmethod
    def reply(text):
        return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def test_success_sends_context_and_keeps_key_out_of_url(self):
        text = "Ukuran bawaannya 4096 byte. [05_sqlite_indexing_internals.md, p.1]"
        answer, _ = self.ask(self.question, generator=self.adapter(self.reply(text)))
        self.assertEqual((answer.mode, answer.text), ("gemini", text))
        self.assertEqual(answer.groundedness.score, 1.0)
        self.assertEqual(answer.claims[0].page_num, 1)
        request = self.requests[0]
        self.assertNotIn("kunci-rahasia", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "kunci-rahasia")
        self.assertIn("4096", json.loads(request.data)["contents"][0]["parts"][0]["text"])

    def test_failures_fall_back_to_extractive(self):
        http_error = urllib.error.HTTPError("https://x", 429, "penuh", {}, None)
        self.addCleanup(http_error.close)
        for reply in (http_error, TimeoutError(), {"candidates": []}, self.reply(" ")):
            with self.subTest(repr(reply)):
                answer, _ = self.ask(self.question, generator=self.adapter(reply))
                self.assertEqual(answer.mode, "extractive")
                self.assertFalse(answer.is_refusal)
                self.assertIn("Mode ekstraktif dipakai", answer.notice)
                self.assertNotIn("kunci-rahasia", answer.notice)

    def test_model_refusal_is_respected(self):
        answer, _ = self.ask(self.question, generator=self.adapter(self.reply(REFUSAL_MESSAGE)))
        self.assertTrue(answer.is_refusal)

    def test_out_of_corpus_question_never_reaches_the_api(self):
        answer, _ = self.ask("Siapa presiden pertama?", generator=self.adapter(self.reply("x")))
        self.assertTrue(answer.is_refusal)
        self.assertEqual(self.requests, [])

    def test_missing_key_is_explained(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}), self.assertRaises(GenerationError):
            build_generator("gemini")


class CliAskTests(unittest.TestCase):
    def test_ask_answers_and_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "uji.db")

            def run(*args):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    return cli.main(list(args)), out.getvalue()

            run("ingest", "--db", db)
            code, out = run("ask", "--db", db, "Apa itu target network pada DQN?")
            self.assertEqual(code, 0)
            self.assertIn("salinan jaringan", out)
            self.assertIn("[04_reinforcement_learning_basics.md, p.1]", out)
            code, out = run("ask", "--db", db, "Siapa penemu bola lampu?")
            self.assertEqual(code, 0)
            self.assertIn(REFUSAL_MESSAGE, out)
            code, out = run("calibrate", "--db", db)
            self.assertEqual(code, 0)
            self.assertIn("min_term_coverage", out)


if __name__ == "__main__":
    unittest.main()
