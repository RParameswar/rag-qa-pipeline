# Document Q&A with RAG (Retrieval-Augmented Generation)

Ask questions about your PDFs in plain English. Every answer comes **only** from your documents and cites the file and page. If the answer isn't in the documents, it says **"I don't know"** instead of making something up.

Track A, Project 2 (PRV 201). Team: Rohan Parameswar, Poorva Vakharia, Mohnish Devarajulu, Landon Diakogiannakis.

## Results

Tested on 30 questions about our course syllabus (CS 385, Fall 2026; not included in this repo): 24 with a known answer, and 6 "trick" questions whose answers are not in the document.

| Metric | Result |
|---|---|
| Right chunk retrieved (hybrid search, top 5) | **24/24 = 100%** (original vector-only top 3: 88%) |
| Answers containing all the correct facts | **24/24 = 100%** |
| Trick questions correctly answered "I don't know" | **6/6 = 100%** |
| Average response time | 6.6 s |

See [CHANGELOG.md](CHANGELOG.md) for everything that changed since the first prototype.

---

## What to download

| Install | Why | Link |
|---|---|---|
| **Python 3.11 or 3.12** | Runs the project. On Windows, tick **"Add python.exe to PATH"** during install | https://www.python.org/downloads/ |
| **Git** | Downloads (clones) this repository | https://git-scm.com/downloads |
| **A free Groq API key** | The AI model that writes the answers. Sign up, then go to *API Keys → Create API Key* | https://console.groq.com/keys |
| Ollama *(optional)* | Offline backup model if Groq is down. After installing, run `ollama pull llama3` | https://ollama.com/download |

Everything else (LangChain, ChromaDB, the embedding model, Streamlit) is installed automatically by the setup script. The first run downloads an ~80 MB embedding model, so you need an internet connection.

---

## Quick start (Windows)

Open **Command Prompt** and run:

```bat
git clone https://github.com/gameingwithrohan-cell/rag-qa-pipeline.git
cd rag-qa-pipeline
setup.bat
```

**Before running setup, put at least one PDF into the `docs\` folder** (for example, a course syllabus). The app answers questions about whatever documents are there.

`setup.bat` creates a virtual environment, installs everything, asks you to paste your Groq key, runs the tests, and builds the search index. It takes about 3–5 minutes the first time.

Then start the app:

```bat
run.bat
```

Your browser opens at **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop it.

## Quick start (Mac / Linux)

```bash
git clone https://github.com/gameingwithrohan-cell/rag-qa-pipeline.git
cd rag-qa-pipeline
# put at least one PDF into docs/ first
bash setup.sh
bash run.sh
```

## Manual setup (any OS)

If you prefer to run each step yourself:

```bash
python -m venv venv
venv\Scripts\activate                 # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                # Mac/Linux: cp .env.example .env
#   then open .env and replace your_key_here with your Groq key
pytest -q                             # should say: 7 passed
python ingest.py                      # builds the search index from docs/ (add a PDF there first)
streamlit run app.py                  # opens the web app
```

---

## Using it

**Web app** (`run.bat` or `streamlit run app.py`):
- Type a question, or click one of the example buttons.
- Each answer shows its citations. Expand the source boxes to read the exact text it used.
- **Add your own documents:** use *Add documents* in the sidebar (PDF, TXT or MD), then click *Index uploaded files*.
- Sidebar settings: switch between **hybrid** and **vector** retrieval, and change how many chunks are retrieved (top-k).

**Command line:**
```bash
python ask.py "What is the late homework policy?"
python ask.py          # interactive mode; press Enter on a blank line to quit
```

**Use your own documents from the command line:** put files in `docs/`, then rerun `python ingest.py`.

## Reproducing the evaluation

The 30 test questions are about `CS385_Syllabus_F26.pdf`, which isn't in this repo. Place that file in `docs/` to reproduce our numbers, or rewrite `questions.json` for your own documents.

```bash
python evaluate.py              # retrieval: vector vs hybrid, k=3 and k=5 (hit rate + MRR)
python evaluate.py 3 -v         # explain every miss
python eval_answers.py          # full pipeline on all 30 questions -> results.md (~3 min)
python eval_answers.py --regrade   # re-score saved answers without calling the API
```

---

## How it works

```
OFFLINE   docs/ -> clean (strip repeated headers/footers, fix ligatures)
               -> split into 1000-char chunks (200 overlap)
               -> embed with all-MiniLM-L6-v2 -> store in ChromaDB (with file + page)

ONLINE    question -> vector search (meaning) + BM25 keyword search (exact terms)
                   -> merge rankings with Reciprocal Rank Fusion -> top 5 chunks
                   -> relevance gate: nothing relevant? answer "I don't know" (no LLM call)
                   -> Groq LLM with strict rules -> answer + [source, page]
                      (if Groq fails -> local Ollama)
```

| Component | Choice | Why |
|---|---|---|
| Orchestration | LangChain | Document loaders, splitter and vector store with little glue code |
| Vector database | ChromaDB (cosine) | Local, persistent, free; less setup than FAISS, no cost unlike Pinecone |
| Embeddings | `all-MiniLM-L6-v2` | ~80 MB, runs on a normal CPU, free |
| Keyword search | BM25 (`rank_bm25`) | Catches exact strings (emails, phone numbers) that vector search can miss |
| LLM | Groq `openai/gpt-oss-20b`, temperature 0 | Fast, free tier; Ollama `llama3` as fallback |
| UI | Streamlit | A web app in pure Python |

## Project files

```
app.py            Streamlit web app (chat, upload, sources)
ask.py            Command-line Q&A
ingest.py         Load -> clean -> chunk -> embed -> store
rag_core.py       Settings, hybrid retriever, relevance gate, LLM + fallback
evaluate.py       Retrieval evaluation (hit rate, MRR)
eval_answers.py   End-to-end answer evaluation
questions.json    30-question test set
tests/            Unit tests (pytest)
docs/             Your documents (not committed; add your own)
setup.bat/.sh     One-command setup
run.bat/.sh       Start the web app
.env.example      Template for your API key (copy to .env)
```

## Settings

Edit `.env` to change these without touching code:

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none (required) | Your Groq key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Any Groq chat model |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` or `vector` |
| `MIN_RELEVANCE` | `0.10` | Relevance gate threshold (0 turns it off) |

## Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python and tick **Add to PATH**, or try `py` instead of `python` |
| `activate` blocked in PowerShell | Use Command Prompt, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `Groq failed ... falling back to Ollama` | The key in `.env` is missing or wrong. Check it at console.groq.com |
| `Both Groq and Ollama failed` | Fix the Groq key, or install Ollama and run `ollama pull llama3` |
| Rate-limit errors | The free Groq tier limits requests per minute. Wait a minute and retry |
| The app shows 0 chunks, or "No .pdf/.txt/.md files" | Put a PDF in `docs/`, then run `python ingest.py` |
| `HF_TOKEN` warning | Harmless; ignore it |

## Security

Your API key lives only in `.env`, which `.gitignore` excludes, so it is never committed. **Never paste your key into code or a commit.**

## Limits

- Scanned or image-only PDFs need OCR, which isn't included.
- Tables lose their structure when text is extracted.
- Questions that need facts from many pages at once may be incomplete.
- The free Groq tier rate-limits heavy use.
