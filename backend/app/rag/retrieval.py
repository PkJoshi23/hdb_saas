"""Hybrid retrieval over the index app/rag/index.py builds: FAISS embedding
search fused with BM25 keyword search via reciprocal rank fusion."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np

from app.rag.index import INDEX_DIR, _get_embedder, _load_index, _tokenize


class RetrievedChunk(TypedDict):
    """One chunk as returned by retrieve(): the indexed text and its source
    filename, plus the RRF score retrieve() computed for this query."""

    text: str
    source: str
    score: float


# Reciprocal rank fusion constant for combining the embedding and BM25
# rankings - 60 is the value from the original RRF paper and is not
# sensitive to tuning at this corpus size.
RRF_K = 60

# Soft cap on how many of retrieve()'s top_k slots one source document can
# fill - without it, a document whose content repeats structurally (e.g. the
# same eligibility table given once per scheme) can crowd out every other
# document for a question that's topically close to it. See retrieve().
MAX_CHUNKS_PER_SOURCE = 4


def retrieve(question: str, index_dir: Path = INDEX_DIR, top_k: int = 6) -> list[RetrievedChunk]:
    """Hybrid retrieval: combine the embedding ranking (catches semantic/
    paraphrase matches) with a BM25 keyword ranking (catches exact-term
    matches an embedding can miss, e.g. "bank" vs "financial institutions")
    via reciprocal rank fusion, rather than relying on either alone.

    A cross-encoder reranking pass was tried on top of this and reverted:
    ms-marco-MiniLM-L-6-v2 pulled in the right document for some queries,
    but for others it actively regressed a previously-correct result (e.g.
    it buried the actual "HFE Letter Application Process" doc under
    near-duplicate eligibility boilerplate repeated across three unrelated
    docs, for the exact question that doc exists to answer). Shipping it
    traded one failure mode for a worse one, so RRF alone is what's live."""
    index, records, bm25 = _load_index(index_dir)
    n = len(records)

    # Both rankings below cover the *whole* corpus, not just a top-k slice:
    # index.search(query_vec, n) asks FAISS to rank every vector (RRF needs
    # each hit's rank position, not just whether it's in some top-k window),
    # and BM25's get_scores is already O(n) per query internally. That's
    # O(n log n) work (the sorts) on every call, cache misses included. At
    # this corpus size (a few hundred chunks, IndexFlatIP with no ANN
    # structure) it's sub-millisecond and not worth optimizing - but it
    # doesn't scale past a few thousand chunks un-noticed; a materially
    # larger corpus would need real top-k ANN search (e.g. FAISS HNSW) and
    # a bounded BM25 candidate set instead of ranking everything per query.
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

    # Apply the per-source cap in score order; if it leaves slots unfilled
    # (fewer than top_k chunks exist outside the capped sources), backfill
    # from the highest-scoring leftovers regardless of source, so top_k is
    # always reached rather than silently under-filled.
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
