# Spec: Answer-Cache Write Safety — V1

## Objective

The audit flagged `answer_cache.py`'s read-modify-write cache file as having no file locking, as a "data-loss/race risk under multiple worker processes." Looking at the actual code (`backend/app/rag/answer_cache.py`) to scope this precisely:

- **Within one process**, `lookup()`/`store()` already serialize correctly - both are wrapped in the same `threading.Lock()` (`_lock`), so two concurrent requests in the same process can't interleave a read and a write. This part isn't actually broken.
- **The real, present-day bug**: `_save()` (`json.dump` straight into `CACHE_PATH`) is not atomic. If the process is killed, crashes, or the disk fills up mid-write, `answer_cache.json` is left as a truncated/invalid JSON file - and the next `_load()` (a bare `json.load()`, no error handling) throws, which isn't caught anywhere up the call chain (`answer_policy_question()` → `/ask-policy`), so a single corrupted cache file would 500 every subsequent policy question until someone notices and deletes it. This can happen in a single process, today, with no multi-worker deployment needed.
- **The deployment-dependent risk the audit was really pointing at**: if this app is ever run with more than one worker process (`uvicorn --workers N`) or multiple instances, each process has its own independent `_lock` and its own in-memory `_entries` - they can't coordinate with each other at all. Two processes writing `_save()` at the same moment can interleave their writes and produce exactly the truncated-file corruption above, and even without that, one process's `_entries` simply doesn't know about another process's cached answers, undermining the cache's point. This app runs as a single process today (confirmed via `.claude/launch.json` and `main.py` - no multi-worker config anywhere), which is the same deployment-reality basis the rate-limiting spec used to explicitly defer its own multi-worker caveat.

V1 fixes the present-day bug (atomic writes, so a crash never corrupts the file) and keeps the existing in-process lock, which is already correct for this app's actual deployment. True cross-process coordination is deferred, for the same reason rate limiting's multi-worker-safety was deferred: it would mean solving a problem this single-process deployment doesn't have yet, at the cost of a new dependency or a bigger redesign (SQLite) - better to revisit if the deployment model actually changes.

## Tech Stack

No new dependency - `os.replace` (stdlib, atomic on both POSIX and Windows when source and destination are on the same filesystem, which they are here - same directory) is enough for the atomic-write fix.

## Commands

Unchanged - no new scripts or commands.

## Project Structure

```
backend/app/rag/answer_cache.py   -> _save() rewritten to write-to-temp-then-replace;
                                       _load() given a narrow except for corrupt/missing-
                                       on-disk JSON, falling back to an empty cache rather
                                       than raising
```

## Code Style

```python
import os
import tempfile

def _save() -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file in the same directory, then atomically replace the real
    # file - a crash or interruption mid-write leaves either the old file or the new
    # one intact, never a truncated hybrid of both (os.replace is atomic on the same
    # filesystem, both on POSIX and Windows).
    fd, tmp_path = tempfile.mkstemp(dir=CACHE_PATH.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_entries, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, CACHE_PATH)
    except Exception:
        os.unlink(tmp_path)
        raise
```

Matches this module's existing style: plain functions, no classes, comments explaining the *why* (what failure mode this specifically prevents).

## Testing Strategy

No pytest in this repo. Manual verification:
1. Call `store()` a few times normally; confirm `lookup()` still returns what was stored (no behavior regression).
2. Simulate a corrupt cache file (write garbage bytes into `answer_cache.json` directly) and confirm `lookup()`/`store()` recover gracefully (treat it as an empty cache) instead of raising - this directly tests the `_load()` hardening, since the whole point of the atomic-write fix is that this corrupted-file state should become unreachable going forward, but a *pre-existing* corrupt file (e.g. from before this fix shipped, or from disk-level corruption outside this code's control) should still not crash the app.
3. Kill the process (or interrupt `_save()`) mid-write in a controlled way if practical, to sanity-check the temp-file-then-replace behavior actually leaves a valid file either way.

## Boundaries

- **Always do:** keep the existing `threading.Lock()` - it's still correct and necessary for this process's own concurrent requests; this spec adds atomicity on top of it, not a replacement for it.
- **Ask first:** nothing new here - no new dependency, no schema change to the cache's content (just how it's written to disk).
- **Never do:** let a corrupted cache file crash policy-question answering. `_load()` must degrade to "cache is empty" on any read/parse failure, not propagate the exception - matches this codebase's broader convention (documented repeatedly in `pipeline.py`/`main.py`) of never letting an unhandled exception escape where a clean fallback exists.

## Success Criteria

- `_save()` never leaves `answer_cache.json` in a truncated/invalid state, even if interrupted mid-write (verified by the temp-file-then-replace pattern itself, plus the manual corruption-recovery check above).
- A pre-existing corrupted or unparseable `answer_cache.json` no longer crashes `lookup()`/`store()` - it's treated as an empty cache instead.
- Normal cache behavior (store then look up the same question, FIFO eviction past `MAX_ENTRIES`) is unchanged.

## Out of Scope (Deferred)

- Cross-process coordination (file locking across multiple worker processes, or moving to SQLite) - deferred because this app runs single-process today; revisit if `uvicorn --workers` or multiple instances are ever actually used. Flagged here explicitly, not silently dropped, same as the rate-limiting spec's own multi-worker caveat.
- Cache invalidation/expiry beyond the existing FIFO `MAX_ENTRIES` eviction - unrelated to the write-safety bug this spec targets.

## Open Questions

None - this is a narrowly-scoped bug fix (atomicity + corrupt-file recovery) rather than the broader multi-worker redesign the audit's phrasing could have implied; the scope-narrowing reasoning above is laid out for you to push back on if you actually do want the cross-process version built now.
