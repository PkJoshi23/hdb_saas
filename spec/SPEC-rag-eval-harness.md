# Spec: RAG Eval Harness — V1

## Objective

The RAG pipeline in `backend/app/rag/pipeline.py` has zero evaluation coverage today (confirmed in the 2026-12-22 pipeline audit: no labeled question set, no retrieval metrics, no faithfulness check beyond the generation LLM's own self-reported `"answered"` boolean). This makes every other improvement to the pipeline (chunking tweaks, the previously-reverted reranker, routing accuracy) unmeasurable — there's no baseline to compare against.

V1 builds the smallest harness that gives:
- A **retrieval quality** number: recall@k and MRR of `retrieve()` against a hand-labeled question set, so a future change to chunking, embedding model, or reranking can be judged against a baseline instead of anecdote.
- A **faithfulness** number: whether `answer_policy_question()`'s generated answer is actually grounded in the retrieved context, independent of the pipeline's own `"answered"` self-report, so we know how often that self-report can be trusted.

Users: the project's own developers (not end users) — it's a dev-time/CI-adjacent tool, run manually for V1.

Success looks like: running one command produces a report with per-question pass/fail plus aggregate recall@k, MRR, and a faithfulness breakdown, against a dataset checked into the repo.

## Tech Stack

- Python 3.11, same `backend/.venv` as the rest of the backend.
- No new runtime dependency. Faithfulness judging reuses `app.llm.client.chat_completion` (Gemini → Groq → DeepSeek fallback, already in the codebase).
- No pytest — this is a standalone report-generating script, consistent with `scripts/build_index.py` and `scripts/seed_cache.py`.

## Commands

```
# from backend/, with .venv active and an index already built:
.venv\Scripts\python.exe scripts\eval_rag.py
.venv\Scripts\python.exe scripts\eval_rag.py --retrieval-only   # skip faithfulness (no LLM calls/cost)
.venv\Scripts\python.exe scripts\eval_rag.py --top-k 6          # override retrieve()'s default top_k
```

## Project Structure

```
backend/app/data/eval/
  rag_eval_questions.json   -> the labeled dataset (checked into git)
  results/                  -> timestamped JSON run outputs (gitignored, like app/data/cache/)
backend/scripts/
  eval_rag.py                -> the harness entrypoint
```

## Dataset format

`app/data/eval/rag_eval_questions.json` — a JSON list, one object per question:

```json
{
  "id": "hfe-001",
  "question": "When do I need an HFE letter before buying a resale flat?",
  "expected_sources": ["HFE Letter Application Process"],
  "notes": "optional free-text, e.g. why this question is tricky"
}
```

- `expected_sources`: one or more doc title-stems, matching the keys already used in `HDB_SOURCE_URLS` in `pipeline.py` — doc-level granularity, consistent with the pipeline's existing citation granularity (not chunk-level).
- ~30-50 questions total, covering all 11 docs currently in `app/data/hdb_docs/`, including a handful of deliberately ambiguous/multi-doc questions (e.g. a question whose answer spans both the singles and couples/families grant docs) and 2-3 **unanswerable** questions (expect `expected_sources: []`, used to check the web-fallback path doesn't get triggered on answerable questions and vice versa).

## Code Style

Follow the existing `pipeline.py`/`scripts/*.py` conventions: plain functions, `from __future__ import annotations`, docstrings that explain *why* a design choice was made (not what the code obviously does), `Path`-based file handling, no classes unless state genuinely needs them.

```python
def recall_at_k(hits: list[dict], expected_sources: set[str], k: int) -> bool:
    """True if at least one expected source appears in the top-k retrieved chunks."""
    top_sources = {Path(h["source"]).stem for h in hits[:k]}
    return bool(top_sources & expected_sources) if expected_sources else len(top_sources) == 0
```

## Testing Strategy

This *is* the test/eval layer for the RAG pipeline — there's no separate pytest suite for it in V1. The harness itself should be simple enough to sanity-check by reading its output: running it twice against an unchanged index and dataset should produce identical retrieval metrics (deterministic — no LLM call in the retrieval half), and the faithfulness half's LLM-judge calls should be clearly labeled as non-deterministic in the report.

## Boundaries

- **Always do:** read `retrieve()`/`answer_policy_question()` through their existing public functions in `pipeline.py` — no reaching into FAISS/BM25 internals. Keep the eval script read-only with respect to the index/cache (never calls `build_index()` or writes to `answer_cache.py`'s cache file).
- **Ask first:** changing anything in `pipeline.py` itself (this harness measures it, it doesn't modify it) — if a eval result points at a bug worth fixing, that's a separate follow-up, flagged in the report, not fixed inline. Adding any new pip dependency.
- **Never do:** call `answer_policy_question()` in a way that writes to the real `answer_cache.json` used by production traffic — the harness must either point at the cache module with caching disabled for the run, or accept that answerable questions will get cached (a repeat eval run this would then skip the LLM and just measure the cached answer) and document that trade-off explicitly in the script's docstring rather than silently.

## Success Criteria

- `eval_rag.py` runs end-to-end against the existing index and prints/saves: recall@k (k = the pipeline's default top_k, 6) and MRR aggregated across the dataset, plus a per-question breakdown showing hit/miss and the retrieved vs. expected sources.
- With `--retrieval-only` omitted, also reports a per-question faithfulness verdict (grounded / partially grounded / ungrounded / correctly-declined) from an LLM-judge call, plus an aggregate count, and flags any case where the pipeline's own `"answered"` flag disagrees with the judge's grounded/ungrounded call.
- Dataset has ≥30 questions covering all 11 current docs, including ≥2 multi-doc and ≥2 unanswerable questions.
- Running the harness does not mutate `app/data/index/*` or pollute the production answer cache (per Boundaries above).

## Out of Scope (Deferred)

- CI wiring / scheduled regression runs — V2, once there's a baseline to regress against.
- Chunk-level (span) attribution checking — the pipeline itself is doc-level only right now (see audit); matching that.
- Reranking experiments — this harness is what would make a future reranking attempt measurable, but doesn't itself change retrieval.
- A dashboard/UI for results — JSON + printed summary is enough for V1.
- Automatic dataset generation from the docs (e.g. LLM-generated questions) — hand-written for quality in V1; could reduce labeling effort in V2 once the harness format is proven.

## Open Questions

1. Faithfulness judging model: use the same `chat_completion()` fallback chain as generation (Gemini → Groq → DeepSeek), or deliberately use a *different* provider than whichever answered, to avoid a provider judging its own output? Defaulting to: same chain, simplest, but flagged here since it's a real trade-off.
2. Should the harness track a numeric faithfulness score (e.g. 0-1) or a categorical verdict? Spec above defaults to categorical (grounded/partially/ungrounded/correctly-declined) since there's no prior calibration data — open to a numeric score if you'd rather.
