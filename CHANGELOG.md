# Changelog

## v2.0 (M5 final), December 2026

Each change below responds to a risk named in our M2 design or a weakness found while testing.

| Area | v1 (M3 prototype) | v2 (final) | Why |
|---|---|---|---|
| Retrieval | Vector search only | **Hybrid**: BM25 keyword search + vector search, merged with Reciprocal Rank Fusion | Vector search misses exact strings (emails, phone numbers, room numbers, course codes). M2 Risk 1: retrieval misses |
| Hallucination guard | Prompt only | Stricter numbered-rule prompt + **relevance gate**: if no chunk is relevant enough, return "I don't know" without calling the LLM | M2 Risk 2: hallucination. Also saves API calls on off-topic questions |
| Similarity metric | ChromaDB default (L2) | Cosine similarity | Relevance scores in a clear 0–1 range so the gate threshold is meaningful |
| Cleaning | Regexes hard-coded for one syllabus (`CS 385 Fall 20..`) | **Generic** repeated header/footer detection + re-joins words hyphenated across lines | Works on any new document, not just ours |
| File types | PDF only | PDF, TXT, Markdown | More document types |
| Performance | Embedding model reloaded on every question | Loaded once and cached; BM25 index built once per session | Faster answers in the CLI and web UI |
| Interface | Command line only | **Streamlit web app**: chat history, upload PDFs and re-index from the browser, choose retrieval mode and top-k, view source chunks, latency | Usable by non-programmers; demo-ready |
| Evaluation | Retrieval hit rate, k=3 vs k=5 | Hit rate **and MRR** for vector vs hybrid × k; plus **end-to-end** answer accuracy and refusal rate on 6 unanswerable questions (`eval_answers.py`) | Measure the final answer, not just retrieval |
| Answer grading | — | Fact-based grader: each question lists the facts a correct answer must contain, after normalizing hyphens, bold and spacing. Full answers saved to `results_raw.json`; `--regrade` re-scores without API calls | Exact-phrase matching scored correct paraphrased answers as wrong (8/24); the fair grader gives 24/24 |
| Fallback | Groq → Ollama | Same, plus clear error messages when both fail | M2 Risk 3: API downtime |
| Config | Key exported in the shell; model name hard-coded | `.env` file (git-ignored), with model, mode and threshold overridable | Safer key handling, easier tuning |
| Tests | None | `pytest` unit tests for tokenizing, cleaning, RRF and refusal detection | Catch regressions |
| Docs | README mentioned Llama 3 while the code used gpt-oss-20b | README matches the code | Consistency |

## v1.0 (M3 prototype), November 2026

- PDF → chunks (1000/200) → MiniLM embeddings → ChromaDB
- Groq LLM with a strict prompt and inline citations, Ollama fallback
- CLI (`ask.py`) and a 30-question retrieval harness (`evaluate.py`)
