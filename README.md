# TraceRAG

A local-first hybrid RAG engine that traces every answer back to the sentence, document and page it came from, with a built-in lab that measures how well it works.

It runs fully offline: no API key, no external service. BM25, chunking, rank fusion, refusal and evaluation are implemented in this repository rather than hidden behind a framework.

![Query and trace view](assets/query-trace.png)

## What it does

- **Three chunkers**: fixed window, paragraph and recursive with overlap. Every chunk keeps its exact character span and page number.
- **Three retrievers**: Okapi BM25 written in NumPy, LSA (TF-IDF + truncated SVD), and a hybrid of both with Reciprocal Rank Fusion. Each result carries its raw scores and ranks.
- **Cited answers**: an extractive generator selects source sentences and cites `[document, p.X]`. Nothing is paraphrased, so nothing is invented.
- **Honest refusals**: questions outside the corpus are declined, using thresholds calibrated on a separate question set.
- **Evaluation lab**: evidence-level Recall@K, MRR and Precision@K, plus rejection, false refusal and latency. Every run is stored in SQLite.
- **Web workbench**: query tracing, a 2D knowledge map and the evaluation lab.

## Quick start

Developed and tested on Python 3.14.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # http://127.0.0.1:5025, ingests the sample corpus on first start
```

Or from the command line:

```bash
python cli.py ingest                 # safe to repeat: unchanged files are skipped
python cli.py stats
python cli.py query "Apa itu covering index di SQLite?" --retriever hybrid --strategy paragraph
python cli.py ask "Mengapa collections.deque lebih baik daripada list untuk antrean?"
python cli.py eval                   # full benchmark matrix with LSA ablation
python cli.py calibrate              # recompute refusal thresholds
python -m unittest discover tests
```

To use your own documents, run `python cli.py ingest path/to/folder` with `.pdf`, `.md` or `.txt` files, then recalibrate with questions about them.

## How it works

```text
documents ─> loader ─> 3 chunkers ─> SQLite
                                        │
question ─> tokenizer ─┬─> BM25 ────────┤
                       └─> LSA ─────────┴─> RRF ─> refusal check ─> cited answer
                                                        │
golden questions ───────────────────────────────> evaluation lab
```

Three design decisions matter most:

1. **Relevance is judged per evidence span, not per document.** Each test question stores an exact quote. A chunk counts as relevant only if it contains at least half of that quote. With seven documents, document-level recall is 1.000 for every configuration below, so it cannot tell them apart.
2. **Refusal does not use the RRF score.** RRF only knows ranks, so something is always ranked first, even for nonsense. The decision uses the top chunk's share of matched query words, with raw BM25 and semantic scores as a second check.
3. **Thresholds are calibrated on a separate set.** `calibration_qa_v1.json` shares no questions or quotes with `golden_qa_v1.json`.

## Results

Measured with `python cli.py eval` on 35 questions (14 direct, 14 paraphrased, 7 unanswerable), K = 5, 12 LSA components.

| Retriever | Chunking | Recall@5 | MRR | Precision@5 | Rejection | False refusal | Evidence in answer |
|---|---|---|---|---|---|---|---|
| Semantic | paragraph | 1.000 | **0.911** | 0.200 | 1.000 | 0.286 | 0.850 |
| Hybrid | paragraph | 1.000 | 0.893 | 0.200 | 1.000 | 0.286 | 0.850 |
| BM25 | recursive | 0.964 | 0.876 | 0.243 | 1.000 | 0.286 | 0.825 |
| BM25 | paragraph | 0.964 | 0.869 | 0.193 | 1.000 | **0.179** | 0.783 |
| Hybrid | fixed | 1.000 | 0.857 | 0.207 | 1.000 | 0.214 | 0.795 |
| BM25 | fixed | 0.964 | 0.848 | 0.200 | 1.000 | 0.214 | 0.795 |
| Hybrid | recursive | 0.929 | 0.833 | 0.243 | 1.000 | 0.321 | 0.763 |
| Semantic | fixed | 1.000 | 0.798 | 0.214 | 1.000 | 0.429 | 0.719 |
| Semantic | recursive | 0.929 | 0.794 | 0.243 | 1.000 | 0.464 | 0.833 |

*Rejection* is the share of unanswerable questions declined. *False refusal* is the share of answerable questions wrongly declined. *Evidence in answer* is the share of expected evidence present in answers that were given. Most questions have only one or two relevant chunks, so Precision@5 is low by construction.

What the numbers say:

- **Hybrid was not the best retriever here.** With paragraph chunks, semantic search alone scored slightly higher. Hybrid was steadier: it never ranked last within a chunking strategy.
- **Chunking mattered as much as the retriever.** Semantic search ranges from 0.794 to 0.911 MRR depending only on how the text was split. Paragraph chunks are also the fewest (24, against 41 recursive), which makes ranking easier.
- **Refusing everything off-topic has a price.** With hybrid and paragraph chunks, no direct question was declined, but 8 of 14 paraphrased ones were, because they share few words with the source.

## Limitations

- **Small benchmark.** One question moves recall by about 0.036, so small gaps between rows are not meaningful.
- **Not a fully blind test.** The refusal thresholds were fixed before the golden set was run. The sentence-selection weighting was improved, and the default chunking chosen, after seeing golden results, so the answer columns are somewhat optimistic.
- **Word overlap, not understanding.** LSA is monolingual and learns only from the ingested corpus. The sample corpus is Indonesian with English technical terms, so English questions match only on shared terms. A multilingual embedding model can be added through `BaseEmbeddingProvider`.
- **No stemming.** Indonesian word forms such as *mencegah* and *pencegahan* are treated as unrelated, which contributes to false refusals.
- **Groundedness is lexical.** It is 1.000 in extractive mode by construction and does not show that an answer is correct. Use *Evidence in answer* for that.
- **Text PDFs only.** Scanned pages need OCR first.

## Optional: Gemini

`python cli.py ask "..." --mode gemini` writes the answer with the Gemini API when `GEMINI_API_KEY` is set (`GEMINI_MODEL` overrides the model). The question and retrieved chunks are sent to Google. Off-topic questions are refused locally first, and API failures fall back to the extractive answer. This adapter is covered by tests with simulated responses only.

## Project layout

```text
app.py, cli.py          web workbench and command line
tracerag/ingestion/     loaders and chunkers
tracerag/retrieval/     tokenizer, BM25, LSA, RRF, knowledge map
tracerag/generation/    answers, refusal, calibration, groundedness
tracerag/evaluation/    datasets, metrics, benchmark runner
data/                   sample corpus and question sets
tests/                  90 tests
```

The web server is meant for local use: it binds to `127.0.0.1`, validates input against allowlists, and has no authentication.

## License

Code and sample data are released under the [MIT License](LICENSE). Bundled fonts (Newsreader, IBM Plex Mono) are licensed under the SIL Open Font License; see `static/fonts/`.
