# Implementation Plan: LLM Client Latency & Timeout Hardening V1

Source spec: spec/SPEC-llm-client-latency.md

## Overview

`backend/app/llm/client.py` rebuilds a fresh SDK client (Gemini, Groq, DeepSeek) on every `chat_completion()` call and passes no explicit timeout to any of them. Fix both: cache one client per provider at module level, and pass an explicit, env-overridable timeout to each constructor. Gemini is the priority risk — its SDK has no default timeout at all — so it's verified first, before touching the other two.

## Architecture Decisions

- **Module-level `_get_*_client()` cache functions**, one per provider, mirroring the existing `_get_embedder()` pattern in `app/rag/pipeline.py` — a `dict` or simple `None`-guarded global, built lazily on first call, reused after. Not a single shared cache dict keyed by provider name; three separate functions keep each provider's construction logic (different kwargs, different SDKs) readable on its own, consistent with how `_call_gemini`/`_call_groq`/`_call_deepseek` are already separate functions.
- **Timeout values via env var with a hardcoded fallback default**, read inside each `_get_*_client()` function at call time (not at import time), so tests can still override via monkeypatched env vars without needing a reload.
- **Gemini verified empirically before implementation proceeds past Task 1** — the spec's Open Question (does Gemini's SDK raise a catchable exception on timeout, or hang past it?) is a blocking unknown, not a nice-to-have; Task 1 is a standalone spike to answer it.
- **No change to `chat_completion()`'s per-call `providers` list construction** (line 134-142) — that list exists for test-patching reasons unrelated to this change; only what each `_call_*` does internally changes.

## Task List

### Phase 1: De-risk Gemini's timeout behavior (spike, no production code change)

- [ ] Task 1: Write a small throwaway script (or pytest-free manual check) that calls `genai.Client(api_key=..., http_options={"timeout": 1})` (1ms) against the real Gemini API and confirms it raises an exception caught by `_call_gemini`'s existing `except Exception as e` within a few seconds, rather than hanging. Record the exception type seen.

### Checkpoint: Gemini timeout confirmed safe
- [ ] Task 1's result is unambiguous: either the 1ms timeout call failed fast with a catchable exception (proceed to Phase 2 as planned), or it didn't (stop and report back — the spec's broad `except Exception` may need a narrower fix, or Gemini's timeout may need to be enforced a different way, e.g. wrapping the call in a thread/async timeout).

### Phase 2: Client reuse + explicit timeouts, one provider at a time

- [ ] Task 2: Gemini — add `_get_gemini_client()` (module-level cache, reads `GEMINI_API_KEY` and `GEMINI_TIMEOUT_S` env vars, default 20s, converts to `http_options={"timeout": <ms>}`), replace the inline `genai.Client(...)` construction in `_call_gemini` with a call to it.
- [ ] Task 3: Groq — add `_get_groq_client()` (reads `GROQ_API_KEY` and `GROQ_TIMEOUT_S`, default 20s), replace the inline `Groq(...)` construction in `_call_groq`.
- [ ] Task 4: DeepSeek — add `_get_deepseek_client()` (reads `DEEPSEEK_API_KEY` and `DEEPSEEK_TIMEOUT_S`, default 20s), replace the inline `OpenAI(...)` construction in `_call_deepseek`.

### Checkpoint: Reuse + timeouts verified
- [ ] For each provider: two calls to its `_get_*_client()` in the same process return the identical object (`is`), confirmed by a manual script or quick test.
- [ ] For each provider: the constructed client actually carries the configured timeout (inspect the client object's timeout attribute, or confirm via each SDK's own introspection — e.g. `client.timeout` for Groq/OpenAI, `client._api_client._http_options.timeout` or similar for Gemini — exact attribute path confirmed during implementation, not assumed here).
- [ ] A missing API key still raises the existing `ProviderError` with the same message as before (the cache must not swallow or change that error path).

### Phase 3: End-to-end confirmation

- [ ] Task 5: Run `backend/scripts/eval_rag.py` without `--retrieval-only` against a small sample (or the existing 35-question set if cheap enough) and confirm generation output is unchanged in shape/quality from before this change — confirms the refactor didn't alter `chat_completion()`'s behavior, only its internals.
- [ ] Task 6: Confirm `chat_completion()`'s existing fallback behavior is intact — a simulated/mocked timeout on the first provider (Gemini) still falls through to Groq, logged via the existing `provider_failed`/`provider_succeeded` structured log lines, with no change to log shape.

### Checkpoint: Complete
- [ ] All spec Success Criteria met.
- [ ] No change to `chat_completion()`'s public signature, return type, or total-failure exception message format.
- [ ] `.env`/README (if either documents provider env vars) updated to mention the three new `*_TIMEOUT_S` variables and their defaults — only if such a file already documents the existing `*_API_KEY`/`*_MODEL` vars; otherwise skip (no new documentation file created for this alone).

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Gemini's timeout doesn't fail cleanly (hangs past `http_options.timeout`, or raises something `_call_gemini`'s `except Exception` doesn't actually catch — unlikely since it's bare `Exception`, but the *behavior* could still be "hang" rather than "raise") | High — would mean the fix doesn't actually bound Gemini's worst case | Phase 1 spike isolates and confirms this before any client-reuse code is written; if it fails, stop and report rather than building Phase 2-3 on an unverified assumption |
| Module-level client caching masks a real API-key rotation (key changes mid-process, cached client keeps using the old one) | Low — this is a stateless, short-lived backend process; keys are read from env at process start either way today | Accept as-is; note in spec/plan, don't build cache invalidation for a scenario that doesn't occur in this deployment (process restart already picks up new env vars) |
| Per-provider timeout defaults (20s) are a guess, not measured | Low-Medium | Spec already flags this as an Open Question; defaults are env-overridable, so adjusting later needs no code change |

## Open Questions

Carried from the spec, not yet resolved — resolved during Phase 1/implementation, not before:
- Exact exception type Gemini raises on timeout (answered by Task 1).
- Whether 20s is the right default for all three providers, or should be tighter (e.g. 10s) given they're tried in sequence (deferred to after Task 1-4 land; can be tuned via env var without code changes either way).
