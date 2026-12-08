"""Offline phase: documents -> clean -> chunks -> embeddings -> ChromaDB.
Usage: python ingest.py [docs_dir]
Supports .pdf, .txt and .md. Each run wipes and rebuilds chroma_db/.

v2: header/footer removal is now GENERIC (detects lines that repeat at the
top/bottom of most pages) instead of regexes hard-coded for one syllabus,
so any new document gets cleaned automatically.
"""
import re
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_core import CHUNK_OVERLAP, CHUNK_SIZE, DB_DIR, get_vectorstore

EDGE_LINES = 2  # how many lines at the top/bottom of a page to check


def _shape(line: str) -> str:
    """'Page 3' and 'Page 4' (or 'Fall 2025'/'Fall 2026') count as the same line."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_edges(pages_text: list[str]) -> set[str]:
    """Lines appearing at a page edge on at least half of the pages (min 2)."""
    if len(pages_text) < 2:
        return set()
    counts = Counter()
    for text in pages_text:
        lines = [l for l in text.splitlines() if l.strip()]
        edges = {_shape(l) for l in lines[:EDGE_LINES] + lines[-EDGE_LINES:]}
        counts.update(edges)
    threshold = max(2, len(pages_text) // 2)
    return {s for s, c in counts.items() if c >= threshold and s}


def clean(text: str, repeated: set[str] = frozenset()) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures: ﬁ -> fi
    lines = [l for l in text.splitlines() if _shape(l) not in repeated]
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    return text


def load(path: Path):
    if path.suffix.lower() == ".pdf":
        return PyPDFLoader(str(path)).load()
    return TextLoader(str(path), encoding="utf-8").load()


def main(docs_dir: str = "docs"):
    files = sorted(p for p in Path(docs_dir).rglob("*")
                   if p.suffix.lower() in {".pdf", ".txt", ".md"})
    if not files:
        sys.exit(f"No .pdf/.txt/.md files in {docs_dir}/ - add some and rerun.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for f in files:
        pages = load(f)
        repeated = find_repeated_edges([p.page_content for p in pages])
        for p in pages:
            p.page_content = clean(p.page_content, repeated)
            p.metadata.setdefault("page", 0)
        file_chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
        for i, c in enumerate(file_chunks):
            c.metadata["chunk"] = i
        chunks.extend(file_chunks)
        print(f"loaded {f.name}: {len(pages)} page(s), {len(file_chunks)} chunks, "
              f"removed {len(repeated)} repeated header/footer pattern(s)")

    shutil.rmtree(DB_DIR, ignore_errors=True)  # start clean: no duplicate chunks
    db = get_vectorstore()
    db.add_documents(chunks)
    print(f"stored {len(chunks)} chunks in ChromaDB")


if __name__ == "__main__":
    main(*sys.argv[1:2])
