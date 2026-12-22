# Spec: Incremental Ingestion — V1

## Objective

The audit found `build_index()` (`backend/app/rag/pipeline.py`) always re-parses, re-chunks, and re-embeds every document in `app/data/hdb_docs/` from scratch, every time it's run - adding one new doc, or fixing a typo in an existing one, costs the same full rebuild as changing all 11. The actually expensive step is embedding (`sentence_transformers` import alone measured ~40s cold per `main.py`'s own comments, before any per-chunk encode cost) - re-parsing/re-chunking unchanged HTML and rebuilding FAISS/BM25 from already-known vectors is comparatively cheap.

V1 adds a per-document content-hash check: a doc whose content hasn't changed since the last build reuses its existing chunks and embeddings (via FAISS's `reconstruct`, confirmed to exist via Context7 before this spec was written) instead of being re-parsed and re-embedded. A changed or new doc still gets the full parse/chunk/embed treatment. A doc removed from `hdb_docs/` has its chunks dropped from the rebuilt index. The command stays the same (`build_index()`/`scripts/build_index.py`) - this is a behavior change inside it, not a new script.

## Tech Stack

No new dependency - uses `hashlib` (stdlib) for content hashing and FAISS's existing `reconstruct_n` (confirmed available on `IndexFlatIP`).

## Commands

```
# unchanged - from backend/:
.venv\Scripts\python.exe scripts\build_index.py
```

## Project Structure

```
backend/app/rag/pipeline.py   -> build_index() gains the incremental logic; chunk records
                                   gain a "source_hash" field (sha256 of the source file's
                                   bytes) so a later run can tell what changed
backend/app/data/index/
  chunks.json                  -> same file, each record now also carries source_hash
  docs.faiss, bm25.pkl          -> same files, rebuilt from the mix of reused + freshly
                                    embedded vectors each run (rebuilding these two is cheap -
                                    it's the embedding step this spec targets, not these writes)
```

No new files, no new manifest file - `source_hash` lives directly in the existing `chunks.json` records (which `build_index()` already reads back in on the next run to decide what's reusable), rather than introducing a second file that could drift out of sync with it.

## Code Style

```python
def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Inside build_index(): for each doc_path, compare _file_hash(doc_path) against the
# source_hash already recorded for that source's chunks in the previous run's chunks.json
# (if any - a first run, or a chunks.json predating this change, has none and every doc is
# treated as new, which is always correct, just not yet incremental).
```

Matches `pipeline.py`'s existing style: plain functions, comments explaining *why* (the embedding cost this avoids), not what the code obviously does.

## Testing Strategy

No pytest in this repo. Manual verification, using the existing eval harness as the regression check (per the already-queued "wire the eval harness into a regression check" step):
1. Run `build_index()` once normally (full build, as today).
2. Run it again with no doc changes - confirm (via a log line or returned count, see Success Criteria) that 0 docs were re-embedded, and `eval_rag.py --retrieval-only`'s recall@6/MRR are unchanged from before this change (proves reused vectors are bit-for-bit equivalent, not an approximation).
3. Touch one doc (e.g. append whitespace, a no-op content change vs. a real content change) and confirm only that doc gets re-embedded, and the resulting chunks for it look right.
4. Temporarily remove a doc file and confirm its chunks disappear from the rebuilt `chunks.json` and `eval_rag.py --retrieval-only` reflects that (expect a dip in recall for the questions mapped to that doc, as a sanity check that the removal path actually works - not left in place, reverted after the check).

## Boundaries

- **Always do:** keep `build_index()`'s public signature and return value (`int`, the chunk count) unchanged - `scripts/build_index.py` and anything else calling it should need no changes. Reuse embeddings only when the hash matches exactly (any content change, however small, triggers a full re-embed for that doc - never try to diff *within* a changed doc's chunks).
- **Ask first:** changing the chunk record schema in a way that breaks reading an *old* `chunks.json` written before this change (the plan should treat a missing `source_hash` as "unknown, treat as changed," not error out).
- **Never do:** silently serve stale embeddings for a doc whose content changed (the hash check must be exact-match, not mtime-based - mtime can be wrong after a git checkout or file copy; content hash is the only reliable signal of "did this actually change").

## Success Criteria

- Running `build_index()` twice in a row with no doc changes re-embeds 0 documents on the second run (verified by a printed count, e.g. `scripts/build_index.py`'s existing `print(f"Indexed {n_chunks} chunks.")` extended to also report how many were reused vs. freshly embedded).
- Changing one doc's content causes exactly that doc (not others) to be re-parsed/re-chunked/re-embedded.
- Removing a doc from `hdb_docs/` removes its chunks from the rebuilt index (not left as orphaned stale entries).
- `eval_rag.py --retrieval-only`'s recall@6/MRR after an incremental no-op rebuild are identical to before it (reused vectors are exact, not approximate).
- A `chunks.json` from before this change (no `source_hash` field) still works - first incremental run after upgrading just treats everything as new once, then becomes incremental from then on.

## Out of Scope (Deferred)

- Index versioning / rollback (atomic swap of the three index files, keeping the previous version around) - a real production-readiness gap on its own, but a separate concern from *what gets re-embedded*.
- Moving off `IndexFlatIP` to an ANN index as the corpus grows - unrelated to incremental ingestion itself.
- Scheduled/triggered re-ingestion (a cron job or file-watcher calling `build_index()` automatically) - this spec only makes a manual run of `build_index()` cheaper when most docs are unchanged; it doesn't decide when to run it.

## Open Questions

None - the design (content hash in `chunks.json`, FAISS `reconstruct_n` to avoid re-embedding, full rebuild of the cheap FAISS/BM25 steps) follows directly from the audit's own stated gap and was confirmed against FAISS's actual API before writing this spec.
