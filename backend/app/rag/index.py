"""Builds and loads the FAISS + BM25 index over chunked HDB policy docs.
See app/rag/ingest.py for parsing/chunking and app/rag/retrieval.py for
what queries the index this module builds."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np

from app.rag.ingest import _chunk_text, _parse_doc

APP_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = APP_DIR / "data" / "hdb_docs"
INDEX_DIR = APP_DIR / "data" / "index"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR) -> int:
    """Parse every doc in docs_dir, embed chunks, persist a FAISS index + metadata.

    Always re-parses and re-embeds every doc. This corpus is a handful of
    HDB pages and bge-small-en-v1.5 runs locally, so a full rebuild is cheap
    enough that tracking which docs changed isn't worth the complexity.

    Returns the number of chunks indexed.
    """
    import faiss

    docs_dir = Path(docs_dir)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    doc_paths = sorted(
        p for p in docs_dir.glob("*") if p.suffix.lower() in {".html", ".htm", ".pdf"}
    )
    if not doc_paths:
        raise FileNotFoundError(f"No .html/.htm/.pdf files found in {docs_dir}")

    records: list[dict] = []
    vector_chunks: list[np.ndarray] = []
    embedder = _get_embedder()

    for path in doc_paths:
        markdown = _parse_doc(path)
        doc_chunks = _chunk_text(markdown)
        for chunk in doc_chunks:
            records.append({"text": chunk, "source": path.name})
        if doc_chunks:
            doc_vectors = embedder.encode(doc_chunks, normalize_embeddings=True, show_progress_bar=False)
            vector_chunks.append(np.asarray(doc_vectors, dtype="float32"))

    if not records:
        raise ValueError("Parsed documents but produced no text chunks")

    vectors = np.concatenate(vector_chunks, axis=0)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([_tokenize(r["text"]) for r in records])

    faiss.write_index(index, str(index_dir / "docs.faiss"))
    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    with open(index_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    print(f"build_index: indexed {len(doc_paths)} doc(s), {len(records)} chunk(s).")
    return len(records)


_index_cache: dict[str, tuple] = {}


def _load_index(index_dir: Path = INDEX_DIR):
    import faiss

    index_dir = Path(index_dir)
    cache_key = str(index_dir.resolve())
    if cache_key in _index_cache:
        return _index_cache[cache_key]

    index_path = index_dir / "docs.faiss"
    chunks_path = index_dir / "chunks.json"
    bm25_path = index_dir / "bm25.pkl"
    if not index_path.exists() or not chunks_path.exists() or not bm25_path.exists():
        raise FileNotFoundError(f"No index found in {index_dir}. Run build_index() first.")

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    with open(bm25_path, "rb") as f:
        bm25 = pickle.load(f)

    _index_cache[cache_key] = (index, records, bm25)
    return _index_cache[cache_key]


def warm_up(index_dir: Path = INDEX_DIR) -> None:
    """Loads the embedder and index now rather than lazily on the first request - see
    main.py's startup hook. Raises FileNotFoundError if the index hasn't been built yet."""
    _get_embedder()
    _load_index(index_dir)
