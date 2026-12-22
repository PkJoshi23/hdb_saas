# Spec: Index Load Caching — V1

## Objective

The audit found `_load_index()` (`backend/app/rag/pipeline.py`) re-deserializes the full FAISS index, the BM25 pickle, and the entire `chunks.json` from disk on **every single call to `retrieve()`** - i.e. on every `/ask-policy` and `/ask` request that needs policy search, not once at startup. `main.py`'s own startup warm-up already calls `pipeline._load_index()` once, but only to force the disk reads into the OS page cache - it doesn't keep the returned `(index, records, bm25)` tuple anywhere, so that work is immediately thrown away and redone on the first real request, and every one after it.

V1 caches the loaded tuple at process (module) scope, the same pattern this file already uses for `_get_embedder()` (a `global` variable, populated once, reused after). `retrieve()` keeps its exact same call shape; only `_load_index()`'s internals change.

**Known limitation, stated up front**: this is an in-memory, per-process cache with no invalidation. If `build_index()` is run (e.g. via `scripts/build_index.py`) while the server process is already running, the running server keeps serving the *old* cached index until it's restarted - it won't pick up the rebuild automatically. This is an accepted trade-off, not an oversight: a rebuild already requires redeploying/restarting the server in this project's actual workflow (there's no hot-reload-the-index mechanism, and this spec doesn't add one), so the cache simply makes that existing restart-to-pick-up-changes behavior explicit rather than introducing a new failure mode.

## Tech Stack

No new dependency - a module-level cache, same pattern as `_embedder` in this same file.

## Commands

Unchanged.

## Project Structure

```
backend/app/rag/pipeline.py   -> _load_index() gains a module-level cache, keyed by the
                                   resolved index_dir path (so a caller using a different
                                   index_dir - e.g. a future test - doesn't get a wrong
                                   cached result for the default one)
```

## Code Style

```python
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
```

Matches `_get_embedder()`'s existing style in this file - a module-level cache populated lazily on first use, not an explicit init step.

## Testing Strategy

No pytest in this repo. Manual verification:
1. Call `_load_index()` twice in the same process; confirm the second call returns the *same object* (`is`, not just `==`) as the first - proves it's actually cached, not just coincidentally equal.
2. Time `retrieve()` across several calls in the same process; confirm later calls are meaningfully faster than the first (the first still pays the full disk-read/deserialize cost; later ones shouldn't).
3. Run the eval harness (`eval_rag.py --retrieval-only`) before and after this change; confirm recall@6/MRR are unchanged (this is a pure performance change, not a behavior change - the harness is the regression check).
4. Confirm `FileNotFoundError` (missing index) still raises correctly when no previous successful load has happened for that `index_dir` (the cache must not paper over a genuinely missing index on first call).

## Boundaries

- **Always do:** keep `retrieve()`'s and `_load_index()`'s existing signatures unchanged - this is an internal caching change, not an API change.
- **Ask first:** nothing new here - no dependency, no schema change.
- **Never do:** cache a `FileNotFoundError` result (i.e. don't cache "it's missing" - only cache a successful load, so a later retry after `build_index()` actually runs can succeed without needing a process restart in the one case where the index didn't exist yet at all).

## Success Criteria

- Two calls to `_load_index()` with the same `index_dir` in one process return the identical cached object (verified via `is`).
- `retrieve()`'s observable behavior (what it returns) is unchanged - confirmed by the eval harness giving identical recall@6/MRR before and after.
- A missing index still raises `FileNotFoundError` the first time, and a later call succeeds normally once `build_index()` has actually been run (no incorrect negative caching).

## Out of Scope (Deferred)

- Automatic invalidation/hot-reload when `build_index()` runs while the server is live - explicitly deferred per the Known Limitation above; this project's existing workflow already requires a restart to pick up a rebuilt index, this spec doesn't change that.
- Caching `_get_embedder()` differently - it's already cached the same way; nothing to do there.

## Open Questions

None.
