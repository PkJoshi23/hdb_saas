"""RAG over HDB policy docs: Docling ingestion -> local embeddings -> multi-provider LLM generation."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np

from app.llm.client import chat_completion
from app.rag.cache import answer_cache, web_answer_cache

# Reciprocal rank fusion constant for combining the embedding and BM25
# rankings - 60 is the value from the original RRF paper and is not
# sensitive to tuning at this corpus size.
RRF_K = 60

# Soft cap on how many of retrieve()'s top_k slots one source document can
# fill - without it, a document whose content repeats structurally (e.g. the
# same eligibility table given once per scheme) can crowd out every other
# document for a question that's topically close to it. See retrieve().
MAX_CHUNKS_PER_SOURCE = 4

APP_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = APP_DIR / "data" / "hdb_docs"
INDEX_DIR = APP_DIR / "data" / "index"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 800
MIN_CHUNK_CONTENT_CHARS = 40  # skip chunks that are mostly whitespace/layout noise

# Canonical hdb.gov.sg URL for each file in data/hdb_docs/, keyed by filename stem.
# Found via each page's own self-referencing nav/anchor link (preserved by Docling),
# not guessed - see each doc's own markdown for the matching link, or ask again if a
# doc is renamed or added. A source with no entry here is still shown, just not linked.
HDB_SOURCE_URLS = {
    "Conditions After Buying a New Flat": "https://www.hdb.gov.sg/buying-a-flat/bto-sbf-and-open-booking-of-flats/conditions-after-buying-a-new-flat",
    "Couples and Families": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/couples-and-families",
    "CPF Housing Grant for Singles Buying Resale Flats": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/singles/cpf-housing-grant",
    "CPF Housing Grants for Families Buying Resale Flats": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/couples-and-families/cpf-housing-grants",
    "HFE Letter Application Process": "https://www.hdb.gov.sg/hdb-flat-portal/hfe/get-help/hfe-letter-application-process",
    "Managing the Resale Flat Purchase": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat/resale-flat-planning/managing-the-flat-purchase",
    "Mode of Financing for a Resale Flat": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat/resale-flat-planning/mode-of-financing",
    "Process for Buying a Resale Flat": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat",
    "Singles": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/singles",
    "Housing Loan from HDB": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/housing-loan/housing-loan-from-hdb",
    "Housing Loan from Financial Institutions": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/housing-loan/housing-loan-from-financial-institutions",
}

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def _normalize_whitespace(text: str) -> str:
    """Docling's markdown export for these pages is mostly blank layout padding
    (e.g. one real HDB page was 674K chars of which only ~15K were words) -
    collapse it so chunking operates on actual content."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text)
    return text.strip()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Docling preserves each HDB page's left-nav sidebar as a literal markdown
# link list at the top of the export; it's identical boilerplate across most
# of the 10 docs, so it adds no retrievable content and just pollutes
# matches with shared vocabulary (confirmed empirically: at this threshold,
# every chunk this flags is 100% nav links with no unique prose lost).
_NAV_LINE_RE = re.compile(r"^\s*-\s*\[[^\]]*\]\(https?://\S+\)\s*$")
_NAV_CHUNK_RATIO = 0.6


def _is_nav_boilerplate(chunk: str) -> bool:
    lines = [ln for ln in chunk.split("\n") if ln.strip()]
    if not lines:
        return False
    nav_lines = sum(1 for ln in lines if _NAV_LINE_RE.match(ln))
    return nav_lines / len(lines) >= _NAV_CHUNK_RATIO


# Docling renders some of these pages' wide eligibility/criteria tables with
# markdown separator rows hundreds of characters long - at CHUNK_SIZE=800,
# a run of those separators alone fills multiple whole chunks with nothing
# but dashes (confirmed: ~23% of the pre-filter corpus). Flag only near-pure
# runs (>=0.95) - a table's real header/label text can itself sit next to a
# long separator and still read as mostly "-", so a looser threshold risked
# dropping the few words of unique content those chunks carry.
_DASH_RUN_RE = re.compile(r"-{5,}")
_DASH_CHUNK_RATIO = 0.95


def _is_separator_noise(chunk: str) -> bool:
    non_ws = re.sub(r"\s", "", chunk)
    if not non_ws:
        return False
    dash_chars = sum(len(m.group()) for m in _DASH_RUN_RE.finditer(non_ws))
    return dash_chars / len(non_ws) >= _DASH_CHUNK_RATIO


def _split_table_rows(table_lines: list[str], chunk_size: int) -> list[str]:
    """Pack a markdown table's header + data rows into chunks by whole row,
    never slicing through one. These tables can run tens of thousands of
    characters across just a dozen rows (one eligibility table measured at
    27K chars / 13 rows - Docling pads the separator row to the widest
    cell), so treating the whole table as one atomic unit isn't safe either;
    row-by-row packing is. Docling's own separator row is dropped (it can
    itself run hundreds of chars and carries no content) in favour of a
    short one, generated from the header's column count."""
    if len(table_lines) < 2:
        return [l for l in ("\n".join(table_lines),) if l.strip()]
    header = table_lines[0]
    n_cols = max(header.count("|") - 1, 1)
    separator = "|" + "|".join(["---"] * n_cols) + "|"
    data_rows = table_lines[2:]

    chunks = []
    current_rows: list[str] = []
    base_len = len(header) + len(separator)
    current_len = base_len
    for row in data_rows:
        if current_rows and current_len + len(row) > chunk_size:
            chunks.append("\n".join([header, separator] + current_rows))
            current_rows = []
            current_len = base_len
        current_rows.append(row)
        current_len += len(row)
    if current_rows:
        chunks.append("\n".join([header, separator] + current_rows))
    return chunks


def _split_into_blocks(text: str) -> list[dict]:
    """Split normalized markdown into logical blocks - headings, paragraphs,
    and table row-groups - each tagged with the heading that governs it, so
    a chunk built from deep in a table or section isn't orphaned from what
    it's actually about."""
    lines = text.split("\n")
    blocks: list[dict] = []
    current_heading = ""
    paragraph_lines: list[str] = []
    i = 0

    def flush_paragraph():
        nonlocal paragraph_lines
        if paragraph_lines:
            content = "\n".join(paragraph_lines).strip()
            if content:
                blocks.append({"heading": current_heading, "text": content})
            paragraph_lines = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("|"):
            flush_paragraph()
            start = i
            while i < len(lines) and lines[i].strip().startswith("|"):
                i += 1
            for table_chunk in _split_table_rows(lines[start:i], CHUNK_SIZE):
                blocks.append({"heading": current_heading, "text": table_chunk, "is_table": True})
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            current_heading = stripped.lstrip("#").strip()
            blocks.append({"heading": current_heading, "text": line})
            i += 1
            continue

        if stripped == "":
            flush_paragraph()
            i += 1
            continue

        paragraph_lines.append(line)
        i += 1

    flush_paragraph()
    return blocks


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Structure-aware chunking: pack headings/paragraphs by character count
    like before, but never slice through a markdown table - tables are
    chunked by whole row instead (see _split_table_rows). A fixed character
    window doesn't know a table from prose, so at CHUNK_SIZE=800 it used to
    cut tables into arbitrary fragments - sometimes losing the one row with
    the fact a query actually needed, sometimes producing nothing but a
    table's separator dashes (the _is_nav_boilerplate/_is_separator_noise
    filters below are kept as a defensive backstop, but should now rarely
    fire since nothing is being sliced mid-structure anymore)."""
    text = _normalize_whitespace(text)
    if not text:
        return []

    blocks = _split_into_blocks(text)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    current_heading: str | None = None

    def heading_prefix(heading: str, body: str) -> str:
        if heading and heading != current_heading and not body.lstrip().startswith("#"):
            return f"[{heading}]\n"
        return ""

    def flush():
        nonlocal current_parts, current_len, current_heading
        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())
        current_parts = []
        current_len = 0
        current_heading = None

    for block in blocks:
        body = block["text"]
        heading = block["heading"]

        if block.get("is_table"):
            # table row-groups are already sized for chunk_size - stand alone
            flush()
            current_parts = [heading_prefix(heading, body) + body]
            current_heading = heading
            flush()
            continue

        prefix = heading_prefix(heading, body)
        piece = prefix + body
        if current_parts and current_len + len(piece) > chunk_size:
            flush()
            piece = heading_prefix(heading, body) + body

        current_parts.append(piece)
        current_len += len(piece)
        current_heading = heading

    flush()

    return [
        c for c in chunks
        if len(re.sub(r"\s", "", c)) >= MIN_CHUNK_CONTENT_CHARS
        and not _is_nav_boilerplate(c)
        and not _is_separator_noise(c)
    ]


def _parse_doc(path: Path) -> str:
    """Parse a single HTML/PDF doc with Docling, return markdown (tables preserved)."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(path))
    return result.document.export_to_markdown()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_previous_build(index_dir: Path) -> dict[str, dict] | None:
    """Loads the previous build's chunks.json + FAISS index, grouped by source,
    so build_index() can tell which docs are unchanged and reuse their
    embeddings instead of re-encoding them. Returns None (not an empty dict)
    if there's no previous build to reuse at all - a first run, or one
    missing either artifact - so the caller treats every doc as new rather
    than reusing a partial/inconsistent state.

    A group's "hash" is None whenever its records predate this change (no
    "source_hash" field) or are inconsistent - both cases mean "don't trust
    this as a known-unchanged source," per the spec's rule that a missing
    hash is always treated as changed, never silently assumed to match."""
    import faiss

    chunks_path = index_dir / "chunks.json"
    index_path = index_dir / "docs.faiss"
    if not chunks_path.exists() or not index_path.exists():
        return None

    try:
        with open(chunks_path, "r", encoding="utf-8") as f:
            old_records = json.load(f)
        old_index = faiss.read_index(str(index_path))
    except Exception:
        # A previous build that's missing, truncated, or otherwise unreadable
        # just means "nothing to reuse" - not a reason to fail the rebuild.
        return None

    groups: dict[str, dict] = {}
    for i, record in enumerate(old_records):
        source = record.get("source")
        if source is None:
            continue
        group = groups.setdefault(source, {"hash": record.get("source_hash"), "ids": [], "texts": []})
        if group["hash"] != record.get("source_hash"):
            group["hash"] = None  # inconsistent within the group - don't trust it
        group["ids"].append(i)
        group["texts"].append(record["text"])

    for source, group in groups.items():
        group["vectors"] = (
            old_index.reconstruct_n(group["ids"][0], len(group["ids"]))
            if group["hash"] is not None and group["ids"] == list(range(group["ids"][0], group["ids"][0] + len(group["ids"])))
            else None
        )
        if group["vectors"] is None:
            group["hash"] = None  # non-contiguous positions shouldn't happen, but fail safe into "re-embed" rather than guess
    return groups


def build_index(docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR) -> int:
    """Parse every doc in docs_dir, embed chunks, persist a FAISS index + metadata.

    Incremental: a doc whose content hash matches the previous build's recorded
    hash for that source reuses its existing chunks and embeddings (via FAISS's
    reconstruct_n) instead of being re-parsed and re-embedded - embedding is the
    expensive step here (see this module's docstring / main.py's startup-warmup
    comments on sentence_transformers' import cost), so skipping it for unchanged
    docs is the actual point; FAISS/BM25 are still rebuilt fresh every run since
    that part is cheap at this corpus size. Assumes EMBEDDING_MODEL hasn't
    changed since the previous build - this isn't itself hash-checked, since
    changing it is a deliberate code change, not routine doc editing.

    Returns the number of chunks indexed (unchanged from before this change -
    callers like scripts/build_index.py don't need updating).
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

    previous = _load_previous_build(index_dir)

    records: list[dict] = []
    vector_chunks: list[np.ndarray] = []
    reused_docs = 0
    fresh_docs = 0
    embedder = None  # loaded lazily - a fully-reused build never needs it

    for path in doc_paths:
        current_hash = _file_hash(path)
        prev_group = previous.get(path.name) if previous else None

        if prev_group is not None and prev_group["hash"] == current_hash:
            for text in prev_group["texts"]:
                records.append({"text": text, "source": path.name, "source_hash": current_hash})
            vector_chunks.append(np.asarray(prev_group["vectors"], dtype="float32"))
            reused_docs += 1
            continue

        fresh_docs += 1
        markdown = _parse_doc(path)
        doc_chunks = _chunk_text(markdown)
        for chunk in doc_chunks:
            records.append({"text": chunk, "source": path.name, "source_hash": current_hash})
        if doc_chunks:
            if embedder is None:
                embedder = _get_embedder()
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

    print(f"build_index: {reused_docs} doc(s) reused (unchanged), {fresh_docs} doc(s) re-embedded (new/changed).")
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


def retrieve(question: str, index_dir: Path = INDEX_DIR, top_k: int = 6) -> list[dict]:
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


SYSTEM_PROMPT = (
    "You are an assistant answering questions about HDB (Singapore Housing & "
    "Development Board) policies. Answer using the provided context - if it "
    "covers the topic, use it to give a complete, helpful answer, combining "
    "information across the different sources given and covering different "
    "cases (e.g. singles vs. couples/families) where relevant, even if the "
    "question itself didn't say which applies. "
    'Respond with ONLY a JSON object of this exact shape, no other text: '
    '{"answered": boolean, "answer": string}. Set "answered" to false, and '
    '"answer" to an empty string, only if the context has nothing relevant '
    "to the question at all - don't decline just because it doesn't address "
    "every detail or specific circumstance, and don't invent anything the "
    "context doesn't support. In particular: if the question names a "
    "specific scheme, grant or programme and the context doesn't use that "
    "exact name, don't assume a differently-named scheme you do see is a "
    "match - say what the context does cover instead, and note that it "
    "doesn't confirm the specific one asked about. And if the context covers "
    "the general topic but doesn't state the specific detail asked (e.g. "
    "which step comes first, or an exact figure), say what it does cover "
    "and that it doesn't specify that detail, rather than asserting one. "
    "Never state a specific name, order, or figure as if the context "
    "confirms it unless the context actually says that. Otherwise set \"answered\" "
    "to true and write the answer as a short list of points, not a paragraph: "
    "one idea per line, each line starting with \"\u2022 \" (a bullet character "
    "then a space), with no other markdown formatting (no asterisks, headings, "
    "or bracketed citations) and no acronym expansions unless the expansion "
    "appears verbatim in the context. Use as few points as the question needs "
    "- often 2 to 5 - not one point per sentence of context. This is shown as "
    "plain text with line breaks preserved, and sources are displayed "
    "separately."
)

WEB_SYSTEM_PROMPT = (
    "You are an assistant answering a question about HDB (Singapore Housing & "
    "Development Board) resale flats. HDB's own policy pages didn't cover this, "
    "so you're given general web search results instead. Answer using ONLY "
    "those results; if they don't answer the question either, say so rather "
    "than guessing. Make clear this isn't official HDB information and that "
    "the user should confirm it on HDB's own website. Write the answer as a "
    "short list of points, not a paragraph: one idea per line, each line "
    "starting with \"\u2022 \" (a bullet character then a space), with no "
    "other markdown formatting (no asterisks, headings, or bracketed "
    "citations) - sources are displayed separately."
)


def _clean_answer(text: str) -> str:
    """Model compliance with "no markdown" in the prompt is inconsistent, so
    strip common markdown/citation artifacts rather than rely on it."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)\*(.*?)\*(?!\w)", r"\1", text)
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"\[Source:?[^\]]*\]", "", text, flags=re.IGNORECASE)
    # A trailing "Sources: ..." paragraph duplicates the source chips the UI
    # already renders from retrieval/search metadata.
    text = re.sub(r"\n\n(?:Source|Sources):\s.*\Z", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _web_search(query: str, max_results: int = 5) -> list[dict]:
    from ddgs import DDGS

    try:
        return DDGS().text(query, max_results=max_results)
    except Exception:
        # Free/no-key search: best-effort. Rate limits or network hiccups
        # shouldn't break the request - just fall through to no-answer.
        return []


def _answer_from_web(question: str) -> dict:
    results = _web_search(f"HDB {question}")
    if not results:
        return {
            "answer": (
                "I couldn't find this in HDB's own pages, and a web search "
                "didn't turn up anything useful either."
            ),
            "sources": [],
            "source": "web",
        }

    context = "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in results)

    # Nothing left to fall back to here - if every provider fails, this
    # RuntimeError is what /ask and /ask-policy's own `except RuntimeError`
    # turns into a clean 503 (an unhandled exception's 500 would bypass
    # CORSMiddleware entirely).
    answer_text = chat_completion(
        messages=[
            {"role": "system", "content": WEB_SYSTEM_PROMPT},
            {"role": "user", "content": f"Search results:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.1,
    )
    answer = _clean_answer(answer_text)
    sources = [
        {
            "title": r["title"],
            "url": r.get("href") if str(r.get("href", "")).startswith(("http://", "https://")) else None,
        }
        for r in results
    ]
    result = {"answer": answer, "sources": sources, "source": "web"}
    web_answer_cache.store(question, result)
    return result


def answer_policy_question(question: str, index_dir: Path = INDEX_DIR, top_k: int = 6) -> dict:
    cached = answer_cache.lookup(question)
    if cached is not None:
        return cached

    # Checked here, before RAG retrieval and its own LLM call, not just inside
    # _answer_from_web - the whole point of caching a web answer is to skip
    # the HDB-doc check too on a repeat of the same question, not only the
    # web search. This does mean a question that's since been added to the
    # HDB docs can still get a stale cached web answer for up to TTL_SECONDS
    # (see app/rag/cache.py) - accepted tradeoff given the short TTL.
    web_cached = web_answer_cache.lookup(question)
    if web_cached is not None:
        return web_cached

    hits = retrieve(question, index_dir=index_dir, top_k=top_k)
    context = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)

    try:
        parsed = chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            json_mode=True,
            temperature=0.1,
        )
    except RuntimeError:
        # chat_completion already tried every provider (and, under
        # json_mode, already treats a provider's own malformed JSON as that
        # provider's failure) - this means all of them failed outright.
        # That's now rare enough, and the lower-confidence web fallback
        # good enough, that it's worth trying rather than hard-failing the
        # request.
        parsed = {"answered": False}

    # `is not True` rather than `not parsed.get(...)`: a falsy-looking but
    # truthy value (e.g. the JSON *string* "false", which `not` treats as
    # answered since non-empty strings are truthy) must still fail safe into
    # the fallback, not skip it.
    if parsed.get("answered") is not True:
        return _answer_from_web(question)

    answer = _clean_answer(parsed.get("answer", ""))
    titles = sorted({Path(h["source"]).stem for h in hits})
    sources = [{"title": t, "url": HDB_SOURCE_URLS.get(t)} for t in titles]
    result = {"answer": answer, "sources": sources, "source": "hdb"}
    answer_cache.store(question, result)
    return result
