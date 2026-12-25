"""Hybrid retrieval over the index app/rag/index.py builds: FAISS embedding
search fused with BM25 keyword search via reciprocal rank fusion."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np

from app.rag.index import INDEX_DIR, _get_embedder, _load_index, _tokenize


class RetrievedChunk(TypedDict):
    """A chunk's text, source file, and RRF score for one query."""

    text: str
    source: str
    score: float


# RRF constant for blending embedding + BM25 rankings (standard default).
RRF_K = 60

# Caps how many top_k slots one source doc can fill, so repetitive content
# in one doc can't crowd out other relevant docs. See retrieve().
MAX_CHUNKS_PER_SOURCE = 4


def retrieve(question: str, index_dir: Path = INDEX_DIR, top_k: int = 6) -> list[RetrievedChunk]:
    """Hybrid retrieval: fuses embedding search (semantic matches) with
    BM25 (exact-term matches) via reciprocal rank fusion. A cross-encoder
    reranking pass was tried on top of this and reverted - it regressed
    more queries than it fixed, so RRF alone is what's live."""
    index, records, bm25 = _load_index(index_dir)
    n = len(records)

    # Both rankings scan the whole corpus, not just top-k (RRF needs each
    # hit's rank). Fine at this size; would need real top-k ANN search if
    # the corpus grows by orders of magnitude.
    embedder = _get_embedder()
    query_vec = embedder.encode([question], normalize_embeddings=True)
    query_vec = np.asarray(query_vec, dtype="float32")
    _, embed_order = index.search(query_vec, n)
    embed_order = [idx for idx in embed_order[0] if idx != -1]

    bm25_scores = bm25.get_scores(_tokenize(question))
    bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)

    rrf_scores = [0.0] * n
    for rank, idx in enumerate(embed_order):
        rrf_scores[idx] += 1.0 / (RRF_K + rank)
    for rank, idx in enumerate(bm25_order):
        rrf_scores[idx] += 1.0 / (RRF_K + rank)

    ranked = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)

    # Apply the per-source cap, then backfill from leftovers if that left
    # top_k under-filled.
    per_source_count: dict[str, int] = {}
    selected: list[int] = []
    leftover: list[int] = []
    for idx in ranked:
        source = records[idx]["source"]
        if per_source_count.get(source, 0) < MAX_CHUNKS_PER_SOURCE:
            selected.append(idx)
            per_source_count[source] = per_source_count.get(source, 0) + 1
        else:
            leftover.append(idx)
        if len(selected) >= top_k:
            break
    if len(selected) < top_k:
        selected.extend(leftover[: top_k - len(selected)])

    hits = []
    for idx in selected:
        hit = dict(records[idx])
        hit["score"] = rrf_scores[idx]
        hits.append(hit)
    return hits
