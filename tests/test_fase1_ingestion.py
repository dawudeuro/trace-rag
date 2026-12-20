"""Uji Fase 1: loader, chunker, storage, dan CLI ingest/stats."""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from tracerag.config import TraceConfig  # noqa: E402
from tracerag.ingestion import (  # noqa: E402
    STRATEGIES,
    DocumentLoadError,
    FixedSizeChunker,
    LoadedDocument,
    PageContent,
    RecursiveOverlapChunker,
    SentenceParagraphChunker,
    build_chunkers,
    find_documents,
    load_document,
)
from tracerag.ingestion.pipeline import ingest_path  # noqa: E402
from tracerag.storage import Storage  # noqa: E402

CORPUS = TraceConfig().corpus_dir


def make_doc(*pages: str) -> LoadedDocument:
    return LoadedDocument(
        doc_key="uji.md",
        filename="uji.md",
        file_type="md",
        title="Uji",
        pages=[PageContent(i, text) for i, text in enumerate(pages, start=1)],
        sha256="0" * 64,
    )


def words(count: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name: str, content: str | bytes) -> Path:
        path = self.dir / name
        path.write_bytes(content.encode() if isinstance(content, str) else content)
        return path


class LoaderTests(TempDirCase):
    def test_markdown_title_ignores_code_fence(self):
        path = self.write("a.md", "```sh\n# komentar\n```\n\n# Judul Asli\n\nIsi.\n")
        doc = load_document(path)
        self.assertEqual((doc.title, doc.file_type, doc.doc_key), ("Judul Asli", "md", "a.md"))

    def test_txt_uses_stem_and_normalizes_bom_and_newlines(self):
        doc = load_document(self.write("catatan.txt", b"\xef\xbb\xbfsatu\r\ndua\rtiga"))
        self.assertEqual(doc.title, "catatan")
        self.assertEqual(doc.pages, [PageContent(1, "satu\ndua\ntiga")])

    def test_pdf_pages_keep_their_numbers(self):
        doc = load_document(CORPUS / "07_python_performance_guide.pdf")
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(doc.title, "Panduan Performa Python")
        self.assertEqual([p.page_num for p in doc.pages], [1, 2, 3, 4])
        self.assertIn("cProfile", doc.pages[0].text)
        self.assertIn("collections.deque", doc.pages[1].text)
        self.assertIn("Broadcasting", doc.pages[2].text)
        self.assertIn("Global Interpreter Lock", doc.pages[3].text)

    def test_unreadable_documents_raise_clear_error(self):
        cases = {
            "kosong.md": "  \n\n",
            "rusak.pdf": "ini bukan pdf",
            "biner.txt": b"\xff\xfe\x00\x81",
            "gambar.png": "x",
        }
        for name, content in cases.items():
            with self.subTest(name), self.assertRaises(DocumentLoadError):
                load_document(self.write(name, content))

    def test_find_documents_filters_and_sorts(self):
        for name in ("b.txt", "a.MD", "c.png", ".tersembunyi.md"):
            self.write(name, "x")
        self.assertEqual([p.name for p in find_documents(self.dir)], ["a.MD", "b.txt"])
        with self.assertRaises(DocumentLoadError):
            find_documents(self.dir / "tidak_ada")


class ChunkerTests(unittest.TestCase):
    def assert_exact_spans(self, doc, chunks):
        pages = {p.page_num: p.text for p in doc.pages}
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        for c in chunks:
            self.assertEqual(pages[c.page_num][c.char_start : c.char_end], c.text)
            self.assertEqual(c.token_count, len(c.text.split()))
            self.assertEqual(c.text, c.text.strip())
            self.assertGreater(c.token_count, 0)

    def assert_no_word_lost(self, doc, chunks):
        for page in doc.pages:
            covered = [(c.char_start, c.char_end) for c in chunks if c.page_num == page.page_num]
            for word in re.finditer(r"\S+", page.text):
                self.assertTrue(
                    any(s <= word.start() and word.end() <= e for s, e in covered),
                    f"kata hilang: {word.group()!r} (hlm {page.page_num})",
                )

    def test_invariants_on_corpus_and_small_limits(self):
        docs = [load_document(p) for p in find_documents(CORPUS)]
        small = TraceConfig(
            fixed_chunk_size=12,
            fixed_overlap=4,
            paragraph_max_words=12,
            recursive_max_words=12,
            recursive_overlap_words=4,
        )
        for config in (TraceConfig(), small):
            limits = {
                "fixed": config.fixed_chunk_size,
                "paragraph": config.paragraph_max_words,
                "recursive": config.recursive_max_words,
            }
            for name, chunker in build_chunkers(config).items():
                for doc in docs:
                    with self.subTest(strategy=name, doc=doc.doc_key, limit=limits[name]):
                        chunks = chunker.chunk(doc)
                        self.assert_exact_spans(doc, chunks)
                        self.assert_no_word_lost(doc, chunks)
                        self.assertLessEqual(max(c.token_count for c in chunks), limits[name])
                        self.assertEqual(chunks, chunker.chunk(doc))

    def test_fixed_window_and_overlap(self):
        chunks = FixedSizeChunker(10, 3).chunk(make_doc(words(24)))
        self.assertEqual([c.token_count for c in chunks], [10, 10, 10])
        for before, after in zip(chunks, chunks[1:]):
            self.assertEqual(before.text.split()[-3:], after.text.split()[:3])

    def test_fixed_has_no_redundant_tail(self):
        self.assertEqual(len(FixedSizeChunker(10, 3).chunk(make_doc(words(10)))), 1)
        self.assertEqual(len(FixedSizeChunker(10, 3).chunk(make_doc(words(17)))), 2)

    def test_empty_page_is_skipped_but_numbering_is_kept(self):
        for chunker in build_chunkers().values():
            with self.subTest(chunker.strategy):
                chunks = chunker.chunk(make_doc("halaman satu", " \n ", "halaman tiga"))
                self.assertEqual([c.page_num for c in chunks], [1, 3])

    def test_paragraph_keeps_paragraphs_whole(self):
        text = f"{words(6, 'a')}\n\n{words(6, 'b')}\n\n{words(3, 'c')}"
        chunks = SentenceParagraphChunker(10).chunk(make_doc(text))
        self.assertEqual([c.text for c in chunks], [words(6, "a"), f"{words(6, 'b')}\n\n{words(3, 'c')}"])

    def test_paragraph_moves_heading_with_its_content(self):
        text = f"{words(7, 'a')}\n\n## Judul\n\n{words(7, 'b')}"
        chunks = SentenceParagraphChunker(10).chunk(make_doc(text))
        self.assertEqual([c.text for c in chunks], [words(7, "a"), f"## Judul\n\n{words(7, 'b')}"])

    def test_long_paragraph_splits_at_sentences(self):
        text = "Satu dua tiga empat. Lima enam tujuh, mis. Delapan. Sembilan sepuluh 0.5 sebelas."
        chunks = SentenceParagraphChunker(5).chunk(make_doc(text))
        self.assertEqual(
            [c.text for c in chunks],
            ["Satu dua tiga empat.", "Lima enam tujuh, mis. Delapan.", "Sembilan sepuluh 0.5 sebelas."],
        )

    def test_recursive_splits_at_headings_first(self):
        text = f"# A\n\n{words(8, 'a')}\n\n# B\n\n{words(8, 'b')}"
        chunks = RecursiveOverlapChunker(12, 0).chunk(make_doc(text))
        self.assertEqual([c.text.split("\n")[0] for c in chunks], ["# A", "# B"])

    def test_recursive_overlap_starts_at_sentence_when_possible(self):
        text = (
            "Kalimat pertama cukup panjang sekali ya. Ekor pendek ini.\n\n"
            "Paragraf kedua juga berisi sembilan kata yang biasa saja."
        )
        chunks = RecursiveOverlapChunker(14, 4).chunk(make_doc(text))
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[1].text.startswith("Ekor pendek ini.\n\nParagraf kedua"))

    def test_hash_inside_code_fence_is_not_a_heading(self):
        code = "```python\n# bukan judul\nx = 1\n\ny = 2\n```"
        chunks = SentenceParagraphChunker(12).chunk(make_doc(f"{words(5)}\n\n{code}\n\n{words(5, 'z')}"))
        self.assertTrue(any(code in c.text for c in chunks))

    def test_invalid_sizes_rejected(self):
        for build in (
            lambda: FixedSizeChunker(0, 0),
            lambda: FixedSizeChunker(10, 10),
            lambda: RecursiveOverlapChunker(10, -1),
            lambda: SentenceParagraphChunker(0),
        ):
            with self.assertRaises(ValueError):
                build()


class StorageTests(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.storage = Storage(":memory:")
        self.addCleanup(self.storage.close)

    def rows(self, table: str) -> list[tuple]:
        self.assertIn(table, ("documents", "chunks"))
        return [tuple(r) for r in self.storage.conn.execute(f"SELECT * FROM {table} ORDER BY id")]

    def test_reingest_unchanged_leaves_database_identical(self):
        first = ingest_path(CORPUS, self.storage)
        before = self.rows("documents"), self.rows("chunks")
        second = ingest_path(CORPUS, self.storage)
        self.assertEqual({r.status for r in first}, {"new"})
        self.assertEqual({r.status for r in second}, {"unchanged"})
        self.assertEqual((self.rows("documents"), self.rows("chunks")), before)

    def test_changed_file_replaces_old_chunks(self):
        path = self.write("a.md", "# A\n\nisi lama")
        ingest_path(path, self.storage)
        old_id = self.storage.get_document("a.md")["id"]
        self.write("a.md", "# B\n\nisi baru")
        self.assertEqual(ingest_path(path, self.storage)[0].status, "updated")

        row = self.storage.get_document("a.md")
        self.assertEqual((row["id"], row["title"]), (old_id, "B"))
        for strategy in STRATEGIES:
            texts = [c["text"] for c in self.storage.get_chunks(strategy)]
            self.assertEqual(texts, ["# B\n\nisi baru"])

    def test_force_applies_new_chunk_settings(self):
        path = self.write("a.txt", words(50))
        ingest_path(path, self.storage)
        config = TraceConfig(fixed_chunk_size=10, fixed_overlap=0)
        self.assertEqual(ingest_path(path, self.storage, config)[0].status, "unchanged")
        ingest_path(path, self.storage, config, force=True)
        self.assertEqual(len(self.storage.get_chunks("fixed")), 5)

    def test_failed_save_rolls_back(self):
        path = self.write("a.md", "isi lama")
        ingest_path(path, self.storage)
        before = self.rows("documents"), self.rows("chunks")
        self.write("a.md", "isi baru")
        doc = load_document(path)
        chunk = FixedSizeChunker().chunk(doc)[0]
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.save_document(doc, [chunk, chunk])  # melanggar UNIQUE
        self.assertEqual((self.rows("documents"), self.rows("chunks")), before)

    def test_delete_cascades_to_chunks(self):
        ingest_path(self.write("a.md", "isi"), self.storage)
        self.assertTrue(self.storage.delete_document("a.md"))
        self.assertEqual(self.rows("chunks"), [])
        self.assertFalse(self.storage.delete_document("a.md"))

    def test_values_are_parameterized(self):
        name = "x'); DROP TABLE chunks; --.md"
        ingest_path(self.write(name, "isi 'kutip'"), self.storage)
        self.assertEqual(self.storage.get_document(name)["doc_key"], name)
        self.assertEqual(len(self.rows("chunks")), len(STRATEGIES))


class CorpusTests(unittest.TestCase):
    def test_seven_documents_within_length_target(self):
        docs = [load_document(p) for p in find_documents(CORPUS)]
        self.assertEqual([d.file_type for d in docs], ["md"] * 6 + ["pdf"])
        for doc in docs:
            with self.subTest(doc.doc_key):
                total = sum(len(p.text.split()) for p in doc.pages)
                self.assertTrue(500 <= total <= 900, total)


class CliTests(TempDirCase):
    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([args[0], "--db", str(self.dir / "uji.db"), *args[1:]])
        return code, out.getvalue(), err.getvalue()

    def test_ingest_twice_then_stats(self):
        code, out, _ = self.run_cli("ingest")
        self.assertEqual(code, 0)
        self.assertIn("7 baru, 0 diperbarui, 0 tidak berubah, 0 gagal", out)
        first_stats = self.run_cli("stats")
        code, out, _ = self.run_cli("ingest")
        self.assertEqual(code, 0)
        self.assertIn("0 baru, 0 diperbarui, 7 tidak berubah, 0 gagal", out)
        self.assertEqual(self.run_cli("stats"), first_stats)
        self.assertIn("Dokumen: 7", first_stats[1])
        for strategy in STRATEGIES:
            self.assertIn(strategy, first_stats[1])

    def test_one_bad_file_does_not_stop_the_rest(self):
        folder = self.dir / "docs"
        folder.mkdir()
        (folder / "a_rusak.pdf").write_text("bukan pdf")
        (folder / "b_baik.md").write_text("isi")
        code, out, _ = self.run_cli("ingest", str(folder))
        self.assertEqual(code, 1)
        self.assertIn("[gagal] a_rusak.pdf", out)
        self.assertIn("[baru] b_baik.md", out)

    def test_friendly_errors(self):
        code, _, err = self.run_cli("stats")
        self.assertEqual(code, 1)
        self.assertIn("cli.py ingest", err)
        self.assertFalse((self.dir / "uji.db").exists())
        code, _, err = self.run_cli("ingest", str(self.dir / "tidak_ada"))
        self.assertEqual(code, 1)
        self.assertIn("Path tidak ditemukan", err)


if __name__ == "__main__":
    unittest.main()
