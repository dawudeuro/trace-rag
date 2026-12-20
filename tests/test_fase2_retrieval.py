"""Uji Fase 2: tokenizer, BM25, semantic, hybrid RRF, peta pengetahuan, CLI query."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from tracerag.config import TraceConfig  # noqa: E402
from tracerag.ingestion import STRATEGIES  # noqa: E402
from tracerag.ingestion.pipeline import ingest_path  # noqa: E402
from tracerag.retrieval import (  # noqa: E402
    RETRIEVERS,
    BaseEmbeddingProvider,
    BM25Retriever,
    Chunk,
    HybridRRFRetriever,
    LSARetriever,
    build_knowledge_map,
    build_retriever,
    chunks_from_rows,
)
from tracerag.retrieval.tokenizer import content_tokens, tokenize  # noqa: E402
from tracerag.storage import Storage  # noqa: E402


def make_chunks(*texts: str) -> list[Chunk]:
    return [Chunk(i, f"d{i}.md", 1, 0, len(t), t) for i, t in enumerate(texts, start=1)]


def corpus_chunks() -> dict[str, list[Chunk]]:
    with Storage(":memory:") as storage:
        ingest_path(TraceConfig().corpus_dir, storage)
        return {s: chunks_from_rows(storage.get_chunks(s)) for s in STRATEGIES}


class TokenizerTests(unittest.TestCase):
    def test_technical_terms(self):
        cases = {
            "functools.lru_cache": ["functools", "lru_cache"],
            "versi 3.12.0, nilai 0,5.": ["versi", "3.12.0", "nilai", "0,5"],
            "K-Means++ & `n_init`": ["k", "means", "n_init"],
            "explained_variance_ratio_": ["explained_variance_ratio"],
            "ＳＱＬ Injection": ["sql", "injection"],
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(tokenize(text), expected)

    def test_stopwords_removed_only_on_request(self):
        text = "Apa yang dimaksud dengan covering index?"
        self.assertEqual(content_tokens(text), ["covering", "index"])
        self.assertIn("yang", tokenize(text))


class BM25Tests(unittest.TestCase):
    def test_matches_hand_computed_score(self):
        bm25 = BM25Retriever(make_chunks("kucing kucing anjing", "anjing burung", "ikan"))
        idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
        expected = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2))
        np.testing.assert_allclose(bm25.scores("kucing"), [expected, 0, 0])

    def test_rare_terms_weigh_more_and_repeated_query_terms_do_not(self):
        bm25 = BM25Retriever(make_chunks("umum langka", "umum biasa", "umum lain2"))
        self.assertGreater(
            bm25.idf[bm25.vocabulary["langka"]], bm25.idf[bm25.vocabulary["umum"]]
        )
        np.testing.assert_allclose(bm25.scores("langka langka"), bm25.scores("langka"))

    def test_only_matching_chunks_are_returned(self):
        bm25 = BM25Retriever(make_chunks("alfa", "beta", "alfa beta"))
        results = bm25.search("alfa", top_k=5)
        self.assertEqual([r.chunk_id for r in results], [1, 3])
        self.assertEqual([r.bm25_rank for r in results], [1, 2])
        self.assertTrue(all(r.semantic_score is None for r in results))
        self.assertEqual(bm25.search("zzz"), [])


class SemanticTests(unittest.TestCase):
    def test_component_count_is_clamped(self):
        texts = [f"kata{i} topik{i % 2} isi{i}" for i in range(5)]
        for requested, expected in ((2, 2), (50, 4)):
            provider = LSARetriever(make_chunks(*texts), requested).provider
            self.assertEqual(provider.n_components, expected)
            self.assertEqual(len(provider.explained_variance_ratio), expected)

    def test_single_chunk_corpus_works(self):
        results = LSARetriever(make_chunks("covering index sqlite")).search("index")
        self.assertEqual([r.chunk_id for r in results], [1])

    def test_unknown_words_give_no_results(self):
        self.assertEqual(LSARetriever(make_chunks("alfa beta", "gama delta")).search("zzz"), [])

    def test_custom_provider_is_pluggable(self):
        class FirstLetter(BaseEmbeddingProvider):
            def fit(self, texts):
                pass

            def embed(self, texts):
                return np.array([[1.0, 0.0] if t.startswith("a") else [0.0, 1.0] for t in texts])

        retriever = LSARetriever(make_chunks("alfa", "beta"), provider=FirstLetter())
        self.assertEqual([r.chunk_id for r in retriever.search("apel")], [1])


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = corpus_chunks()

    def test_rrf_formula_and_breakdown(self):
        hybrid = build_retriever("hybrid", self.chunks["recursive"])
        results = hybrid.search("Apa fungsi parameter k1 pada BM25?", top_k=20)
        for r in results:
            expected = sum(1 / (60 + rank) for rank in (r.bm25_rank, r.semantic_rank) if rank)
            self.assertAlmostEqual(r.score, expected)
        self.assertEqual(results, sorted(results, key=lambda r: -r.score))

    def test_hybrid_agrees_with_individual_retrievers(self):
        query = "mencegah SQL injection"
        chunks = self.chunks["paragraph"]
        size = len(chunks)
        bm25 = {r.chunk_id: r for r in build_retriever("bm25", chunks).search(query, size)}
        semantic = {r.chunk_id: r for r in build_retriever("semantic", chunks).search(query, size)}
        for r in build_retriever("hybrid", chunks).search(query, size):
            b, s = bm25.get(r.chunk_id), semantic.get(r.chunk_id)
            self.assertEqual((r.bm25_score, r.bm25_rank), (b.score, b.bm25_rank) if b else (None, None))
            self.assertEqual(
                (r.semantic_score, r.semantic_rank), (s.score, s.semantic_rank) if s else (None, None)
            )

    def test_weights_change_the_winner(self):
        chunks = self.chunks["fixed"]
        bm25, semantic = build_retriever("bm25", chunks), build_retriever("semantic", chunks)
        query = "Mengapa threading tidak mempercepat perhitungan Python?"
        only_bm25 = HybridRRFRetriever(bm25, semantic, weight_semantic=0.0).search(query, 3)
        self.assertEqual([r.chunk_id for r in only_bm25], [r.chunk_id for r in bm25.search(query, 3)])

    def test_coverage_uses_content_words_only(self):
        hybrid = build_retriever("hybrid", self.chunks["recursive"])
        top = hybrid.search("Apa itu covering index zzz?", 1)[0]
        self.assertEqual(top.matched_terms, ["covering", "index"])
        self.assertAlmostEqual(top.query_term_coverage, 2 / 3)
        self.assertEqual(hybrid.search("apa yang di dengan itu?"), [])

    def test_all_combinations_find_the_right_document(self):
        questions = {
            "Apa kegunaan target network pada DQN?": "04_reinforcement_learning_basics.md",
            "Kapan sebaiknya memakai collections.deque?": "07_python_performance_guide.pdf",
            "Apa itu covering index di SQLite?": "05_sqlite_indexing_internals.md",
        }
        for strategy in STRATEGIES:
            for name in RETRIEVERS:
                retriever = build_retriever(name, self.chunks[strategy])
                for question, doc_key in questions.items():
                    with self.subTest(strategy=strategy, retriever=name, question=question):
                        results = retriever.search(question, 5)
                        self.assertIn(doc_key, [r.doc_key for r in results])
                        self.assertEqual(results, retriever.search(question, 5))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            build_retriever("dense", self.chunks["fixed"])
        with self.assertRaises(ValueError):
            build_retriever("bm25", [])
        with self.assertRaises(ValueError):
            build_retriever("bm25", self.chunks["fixed"]).search("x", 0)


class KnowledgeMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = corpus_chunks()["recursive"]
        cls.embeddings = LSARetriever(cls.chunks).embeddings

    def test_every_chunk_has_one_labelled_point(self):
        result = build_knowledge_map(self.chunks, self.embeddings)
        self.assertEqual([p.chunk_id for p in result.points], [c.chunk_id for c in self.chunks])
        self.assertTrue(all(result.cluster_labels))
        for p in result.points:
            self.assertEqual(p.cluster_label, result.cluster_labels[p.cluster_id])
            self.assertTrue(math.isfinite(p.x) and math.isfinite(p.y))
        self.assertTrue(0 < result.explained_variance <= 1)
        self.assertEqual(result, build_knowledge_map(self.chunks, self.embeddings))

    def test_cluster_count_can_be_fixed(self):
        result = build_knowledge_map(self.chunks, self.embeddings, n_clusters=4)
        self.assertEqual({p.cluster_id for p in result.points}, {0, 1, 2, 3})

    def test_too_little_data_is_rejected(self):
        with self.assertRaises(ValueError):
            build_knowledge_map(self.chunks[:2], self.embeddings[:2])


class CliQueryTests(unittest.TestCase):
    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(args))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_query_output_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "uji.db")
            self.assertEqual(self.run_cli("query", "--db", db, "apa saja")[0], 1)
            self.run_cli("ingest", "--db", db)
            code, out, _ = self.run_cli("query", "--db", db, "--top-k", "3", "Apa itu GIL?")
            self.assertEqual(code, 0)
            self.assertIn("1. [07_python_performance_guide.pdf, p.4]", out)
            self.assertIn("kata cocok: gil", out)
            for bad in (["--top-k", "21"], ["--retriever", "x"], ["--strategy", "x"]):
                self.assertEqual(self.run_cli("query", "--db", db, *bad, "x")[0], 2)
            code, out, _ = self.run_cli("query", "--db", db, "zzz")
            self.assertEqual((code, "Tidak ada chunk" in out), (0, True))


if __name__ == "__main__":
    unittest.main()
