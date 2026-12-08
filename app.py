"""Web demo UI for the RAG pipeline.
Usage:  streamlit run app.py
Features: chat history, upload your own PDFs and re-index from the browser,
choose vector vs hybrid retrieval and top-k, see sources and latency.
"""
import time
from pathlib import Path

import streamlit as st

import ingest
from rag_core import GROQ_MODEL, RETRIEVAL_MODE, TOP_K, Retriever, answer

DOCS = Path(__file__).parent / "docs"
st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and index...")
def load_retriever():
    return Retriever()


r = load_retriever()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Retrieval", ["hybrid", "vector"],
                    index=0 if RETRIEVAL_MODE == "hybrid" else 1,
                    help="hybrid = BM25 keyword search + vector search, merged with RRF")
    k = st.slider("Chunks to retrieve (top-k)", 1, 10, TOP_K)
    st.caption(f"LLM: Groq `{GROQ_MODEL}` (falls back to local Ollama)")

    st.divider()
    st.header("Documents")
    sources = sorted({Path(d.metadata["source"]).name for d in r.docs})
    st.caption(f"{len(r)} chunks from {len(sources)} file(s)")
    for s in sources:
        st.caption(f"• {s}")

    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md"],
                               accept_multiple_files=True)
    if uploads and st.button("Index uploaded files", type="primary"):
        DOCS.mkdir(exist_ok=True)
        for u in uploads:
            (DOCS / u.name).write_bytes(u.getbuffer())
        with st.spinner("Re-indexing all documents..."):
            ingest.main(str(DOCS))
        load_retriever.clear()
        st.success(f"Indexed {len(uploads)} new file(s)")
        st.rerun()

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Chat ----------------
st.title("📚 Document Q&A")
st.caption("Answers come only from your documents, with page citations. "
           "If the answer isn't there, it says so.")

if "messages" not in st.session_state:
    st.session_state.messages = []

examples = [
    "What is the penalty for submitting homework late?",
    "What is the instructor's email address?",
    "What notes can I bring to exams?",
    "Will the course grades be curved?",
]
cols = st.columns(len(examples))
clicked = next((ex for c, ex in zip(cols, examples) if c.button(ex, use_container_width=True)), None)


def render_sources(msg):
    if msg.get("meta"):
        st.caption(msg["meta"])
    for i, (name, page, text) in enumerate(msg.get("sources", []), 1):
        with st.expander(f"{i}. {name}, p.{page}"):
            st.text(text)


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m)

q = st.chat_input("Ask a question about your documents") or clicked
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        t0 = time.time()
        with st.spinner("Retrieving and generating..."):
            try:
                res = answer(q, k=k, mode=mode, retriever=r)
            except Exception as e:
                res = {"answer": f"Error: {e}", "sources": [], "backend": "error",
                       "best_relevance": 0.0}
        msg = {
            "role": "assistant",
            "content": res["answer"],
            "meta": f"{res['backend']} · {mode} retrieval · k={k} · "
                    f"best relevance {res['best_relevance']:.2f} · {time.time() - t0:.1f}s",
            "sources": [(Path(d.metadata["source"]).name, d.metadata.get("page", 0) + 1,
                         d.page_content) for d in res["sources"]],
        }
        st.markdown(msg["content"])
        render_sources(msg)
    st.session_state.messages.append(msg)
