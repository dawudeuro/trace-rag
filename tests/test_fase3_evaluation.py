"""Uji Fase 3: set soal, metrik tingkat bukti, benchmark, dan CLI eval."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from tracerag.config import TraceConfig  # noqa: E402
from tracerag.evaluation import (  # noqa: E402
    DatasetError,
    Evidence,
    evaluate_ranking,
    format_report,
    load_eval_set,
    run_benchmark,
    run_benchmark_matrix,
)
from tracerag.evaluation.dataset import EvidenceSpan, locate, rebuild_pages  # noqa: E402
from tracerag.evaluation.metrics import answer_evidence_recall, contains_evidence  # noqa: E402
from tracerag.ingestion import STRATEGIES, find_documents, load_document  # noqa: E402
from tracerag.ingestion.pipeline import ingest_path  # noqa: E402
from tracerag.retrieval import (  # noqa: E402
    Chunk,
    RetrievalResult,
    build_retriever,
    chunks_from_rows,
)
from tracerag.storage import Storage  # noqa: E402

CONFIG = TraceConfig()


def result(chunk_id: int, start: int, end: int, doc: str = "a.md", page: int = 1) -> RetrievalResult:
    return RetrievalResult(
        chunk_id, doc, page, start, end, "", 1.0, None, None, None, None, [], 0.0
    )


class MetricsTests(unittest.TestCase):
    def test_half_overlap_is_enough(self):
        span = EvidenceSpan("a.md", 1, 100, 200)
        cases = [((0, 150), True), ((0, 149), False), ((150, 400), True), ((300, 400), False)]
        for (start, end), expected in cases:
            with self.subTest(start=start, end=end):
                self.assertEqual(contains_evidence(result(1, start, end), span), expected)
        self.assertFalse(contains_evidence(result(1, 0, 500, page=2), span))
        self.assertFalse(contains_evidence(result(1, 0, 500, doc="b.md"), span))

    def test_overlapping_chunks_count_evidence_once(self):
        spans = [EvidenceSpan("a.md", 1, 0, 10), EvidenceSpan("a.md", 1, 500, 510)]
        ranking = [result(1, 900, 950), result(2, 0, 50), result(3, 0, 60)]
        metrics = evaluate_ranking(ranking, spans, top_k=5)
        self.assertEqual(metrics.recall_at_k, 0.5)
        self.assertEqual(metrics.precision_at_k, 2 / 5)
        self.assertEqual(metrics.reciprocal_rank, 1 / 2)
        self.assertEqual(metrics.doc_recall_at_k, 1.0)

    def test_results_beyond_k_are_ignored(self):
        ranking = [result(1, 900, 950, "b.md"), result(2, 0, 50)]
        metrics = evaluate_ranking(ranking, [EvidenceSpan("a.md", 1, 0, 10)], top_k=1)
        self.assertEqual(
            (metrics.recall_at_k, metrics.reciprocal_rank, metrics.doc_recall_at_k), (0, 0, 0)
        )

    def test_answer_evidence_is_about_content_not_citations(self):
        evidence = [Evidence("a.md", 1, "Ukuran bawaannya 4096 byte."), Evidence("a.md", 1, "kucing tidur")]
        self.assertEqual(answer_evidence_recall("Ukuran bawaannya 4096 byte [a.md, p.1]", evidence), 0.5)


class DatasetTests(unittest.TestCase):
    def test_golden_set_shape(self):
        golden = load_eval_set(CONFIG.golden_set)
        self.assertGreaterEqual(len(golden.answerable), 20)
        self.assertGreaterEqual(len(golden.unanswerable), 5)
        covered = {e.doc_key for q in golden.answerable for e in q.evidence}
        self.assertEqual(covered, {p.name for p in find_documents(CONFIG.corpus_dir)})

    def test_calibration_set_is_separate_and_has_paraphrases(self):
        golden, calibration = load_eval_set(CONFIG.golden_set), load_eval_set(CONFIG.calibration_set)
        self.assertEqual((len(calibration.answerable), len(calibration.unanswerable)), (5, 5))
        self.assertGreaterEqual(sum(q.style == "paraphrase" for q in calibration.questions), 2)

        def facts(s):
            return {q.question.lower() for q in s.questions} | {
                e.quote for q in s.questions for e in q.evidence
            }

        self.assertFalse(facts(golden) & facts(calibration))

    def test_every_quote_is_found_at_the_same_place_for_every_strategy(self):
        originals = {
            (d.doc_key, p.page_num): p.text
            for d in map(load_document, find_documents(CONFIG.corpus_dir))
            for p in d.pages
        }
        with Storage(":memory:") as storage:
            ingest_path(CONFIG.corpus_dir, storage)
            rebuilt = [rebuild_pages(chunks_from_rows(storage.get_chunks(s))) for s in STRATEGIES]
        for path in (CONFIG.golden_set, CONFIG.calibration_set):
            for question in load_eval_set(path).answerable:
                for evidence in question.evidence:
                    expected = locate(evidence, originals)
                    for pages in rebuilt:
                        self.assertEqual(locate(evidence, pages), expected, question.id)

    def test_locate_ignores_whitespace_but_not_words(self):
        pages = rebuild_pages([Chunk(1, "a.pdf", 2, 3, 20, "satu dua\ntiga  4.")])
        span = locate(Evidence("a.pdf", 2, "dua tiga 4."), pages)
        self.assertEqual((span.char_start, span.char_end), (8, 20))
        for bad in (Evidence("a.pdf", 1, "dua"), Evidence("a.pdf", 2, "lima"), Evidence("a.pdf", 2, "")):
            with self.assertRaises(DatasetError):
                locate(bad, pages)

    def test_invalid_files_are_rejected(self):
        def question(**changes):
            base = {"id": "a", "question": "x", "answerable": False, "style": "s", "evidence": []}
            return {**base, **changes}

        bad = [
            "{",
            json.dumps({"name": "x", "questions": [question(), question()]}),
            json.dumps({"name": "x", "questions": [question(answerable=True)]}),
            json.dumps({"name": "x", "questions": [{"id": "a"}]}),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.json"
            for content in bad:
                path.write_text(content)
                with self.subTest(content[:40]), self.assertRaises(DatasetError):
                    load_eval_set(path)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.storage = Storage(":memory:")
        ingest_path(CONFIG.corpus_dir, cls.storage)
        cls.golden = load_eval_set(CONFIG.golden_set)
        cls.runs = run_benchmark_matrix(cls.storage, cls.golden)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.storage.close()

    def test_matrix_covers_every_combination_once(self):
        keys = [(r.retriever_type, r.chunk_strategy, r.lsa_components) for r in self.runs]
        expected = {("bm25", s, None) for s in STRATEGIES} | {
            (r, s, n) for r in ("semantic", "hybrid") for s in STRATEGIES for n in (8, 12, 20)
        }
        self.assertEqual(len(keys), 21)
        self.assertEqual(set(keys), expected)

    def test_values_are_in_range_and_not_trivially_zero(self):
        for run in self.runs:
            for value in (run.precision_at_k, run.recall_at_k, run.doc_recall_at_k, run.mrr):
                self.assertTrue(0 < value <= 1)
            self.assertLessEqual(run.recall_at_k, run.doc_recall_at_k)
            self.assertGreater(run.avg_latency_ms, 0)

    def test_summary_matches_per_question_details(self):
        for run in self.runs:
            scored = [q for q in run.details["questions"] if "relevant_ranks" in q]
            self.assertEqual(len(scored), len(self.golden.answerable))
            ranks = [q["relevant_ranks"] for q in scored]
            self.assertAlmostEqual(run.mrr, sum(1 / r[0] for r in ranks if r) / len(ranks))

    def test_generation_metrics_stay_empty_without_generator(self):
        chunks = chunks_from_rows(self.storage.get_chunks("fixed"))
        run = run_benchmark(build_retriever("bm25", chunks), self.golden, "fixed", 5)
        self.assertEqual(
            (run.rejection_rate, run.false_refusal_rate, run.avg_groundedness), (None, None, None)
        )
        self.assertIn("belum diukur", format_report([run], self.golden))

    def test_runs_are_stored(self):
        rows = self.storage.list_eval_runs()
        self.assertEqual(len(rows), len(self.runs))
        newest, last = rows[0], self.runs[-1]
        self.assertEqual(
            (newest["retriever_type"], newest["lsa_components"], newest["mrr"]),
            (last.retriever_type, last.lsa_components, last.mrr),
        )
        self.assertEqual(json.loads(newest["details_json"]), last.details)

    def test_report_has_tables_and_precision_note(self):
        report = format_report(self.runs, self.golden)
        self.assertIn("| retriever | chunking | LSA | Recall@5 | MRR |", report)
        self.assertIn("Precision@5 wajar rendah", report)
        self.assertIn("Ablation", report)


class CliEvalTests(unittest.TestCase):
    def test_eval_command(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "uji.db")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                cli.main(["ingest", "--db", db])
                code = cli.main(["eval", "--db", db, "--lsa-components", "12", "--top-k", "3"])
                missing = cli.main(["eval", "--db", db, "--eval-set", "tidak_ada.json"])
            self.assertEqual((code, missing), (0, 1))
            self.assertIn("Recall@3", out.getvalue())
            self.assertIn("9 hasil disimpan", out.getvalue())


if __name__ == "__main__":
    unittest.main()
