"""Shared config + retrieval/generation logic for the RAG pipeline (v2).

v2 changes (see CHANGELOG.md):
  - Hybrid retrieval: BM25 keyword search + vector search, merged with
    Reciprocal Rank Fusion (RRF). Fixes misses on exact strings such as
    emails, phone numbers, room numbers and course codes.
  - Relevance gate: if nothing retrieved is relevant enough, answer
    "I don't know" WITHOUT calling the LLM (cheaper, zero hallucination risk).
  - Embedding model is loaded once and cached (v1 reloaded it on every question).
  - API key / model read from a .env file instead of being hard-coded.
"""
import functools
import os
import re
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Cosine relevance can dip slightly below 0 for unrelated chunks; harmless, so silence the noisy warning.
warnings.filterwarnings("ignore", message="Relevance scores must be between 0 and 1")

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# ---- Tunables (chosen with evaluate.py; see README "Results") ----
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5                       # chosen from evaluate.py: hybrid k=5 = 100% hit rate
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # "hybrid" or "vector"
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.10"))  # relevance gate; 0 disables
RRF_K = 60                      # standard RRF constant
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
DB_DIR = str(ROOT / "chroma_db")
NOT_FOUND = "I don't know - the provided documents do not contain this information."

SYSTEM_PROMPT = (
    "You answer questions about the user's documents.\n"
    "Rules:\n"
    "1. Use ONLY the context provided. Never use outside knowledge.\n"
    "2. If the answer is not in the context, reply exactly: "
    f"\"{NOT_FOUND}\"\n"
    "3. Cite every fact inline like [source: filename, p.N].\n"
    "4. Be concise: one to three sentences unless a list is needed."
)


# ---------------- Vector store ----------------
@functools.lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name="course_docs",
        embedding_function=get_embeddings(),
        persist_directory=DB_DIR,
        collection_metadata={"hnsw:space": "cosine"},  # relevance = cosine similarity
    )


# ---------------- Hybrid retrieval ----------------
def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; keeps emails, phone numbers, '2-3', 'CS385' intact."""
    return re.findall(r"[a-z0-9][a-z0-9@.\-]*[a-z0-9]|[a-z0-9]", text.lower())


def _key(d: Document):
    return (d.metadata.get("source"), d.metadata.get("page"), d.page_content[:200])


def rrf_merge(ranked_lists, k: int, rrf_k: int = RRF_K):
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (rrf_k + rank)."""
    scores, docs = {}, {}
    for ranked in ranked_lists:
        for rank, d in enumerate(ranked, start=1):
            key = _key(d)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            docs.setdefault(key, d)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [docs[key] for key in top]


class Retriever:
    """Vector search + BM25 keyword search over the same ChromaDB chunks."""

    def __init__(self, db: Chroma | None = None):
        from rank_bm25 import BM25Okapi

        self.db = db or get_vectorstore()
        data = self.db.get()
        self.docs = [Document(page_content=t, metadata=m)
                     for t, m in zip(data["documents"], data["metadatas"])]
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    def __len__(self):
        return len(self.docs)

    def keyword_search(self, q: str, n: int) -> list[Document]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in order[:n] if scores[i] > 0]

    def search(self, q: str, k: int = TOP_K, mode: str = RETRIEVAL_MODE):
        """Returns (docs, best_vector_relevance)."""
        pool = max(k * 4, 10)
        vec = self.db.similarity_search_with_relevance_scores(q, k=pool)
        best = vec[0][1] if vec else 0.0
        vec_docs = [d for d, _ in vec]
        if mode == "vector":
            return vec_docs[:k], best
        return rrf_merge([vec_docs, self.keyword_search(q, pool)], k), best


# ---------------- Generation ----------------
def format_context(docs) -> str:
    parts = []
    for d in docs:
        src = Path(d.metadata.get("source", "unknown")).name
        page = d.metadata.get("page", 0) + 1
        parts.append(f"[source: {src}, p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _groq():
    from langchain_groq import ChatGroq
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY not set (put it in .env)")
    return ChatGroq(model=GROQ_MODEL, temperature=0)


def _ollama():
    from langchain_ollama import ChatOllama
    return ChatOllama(model=OLLAMA_MODEL, temperature=0)


def generate(question: str, context: str) -> tuple[str, str]:
    """Try Groq first; fall back to local Ollama (Risk 3 mitigation)."""
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ]
    try:
        return _groq().invoke(messages).content, "groq"
    except Exception as e:
        print(f"[warn] Groq failed ({type(e).__name__}: {e}); falling back to Ollama")
        try:
            return _ollama().invoke(messages).content, "ollama"
        except Exception as e2:
            raise RuntimeError(
                "Both Groq and Ollama failed. Check GROQ_API_KEY in .env, "
                "or start Ollama (`ollama pull llama3`)."
            ) from e2


def answer(question: str, k: int = TOP_K, mode: str = RETRIEVAL_MODE,
           retriever: Retriever | None = None) -> dict:
    r = retriever or Retriever()
    docs, best = r.search(question, k=k, mode=mode)
    if not docs or (MIN_RELEVANCE > 0 and best < MIN_RELEVANCE):
        return {"answer": NOT_FOUND, "sources": [], "backend": "relevance-gate",
                "best_relevance": best}
    text, backend = generate(question, format_context(docs))
    return {"answer": text, "sources": docs, "backend": backend, "best_relevance": best}
