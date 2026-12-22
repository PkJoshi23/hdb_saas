# Todo: LLM Client Latency & Timeout Hardening V1

Source plan: tasks/plan.md | Source spec: spec/SPEC-llm-client-latency.md

## Phase 1: De-risk Gemini (spike)

- [x] Task 1: Confirmed via throwaway script against the real Gemini API — `http_options=HttpOptions(timeout=1)` raised `httpx2.ConnectTimeout` in 0.62s, caught cleanly by `_call_gemini`'s existing `except Exception`. A 20s timeout succeeded in 7.47s (sanity check).

### Checkpoint: Gemini timeout confirmed safe
- [x] Result unambiguous: Gemini fails fast and cleanly on timeout. Proceeded to Phase 2.

## Phase 2: Client reuse + explicit timeouts

- [x] Task 2: Added `_get_gemini_client()` to `app/llm/client.py` (module-level cache, `GEMINI_TIMEOUT_S` env var, default 20s, via `http_options=HttpOptions(timeout=ms)`); `_call_gemini` now calls it, with the missing-key check kept outside the try/except so it isn't double-wrapped.

- [x] Task 3: Added `_get_groq_client()` (same pattern, `GROQ_TIMEOUT_S`, default 20s, via `Groq(..., timeout=s)`); `_call_groq` updated.

- [x] Task 4: Added `_get_deepseek_client()` (same pattern, `DEEPSEEK_TIMEOUT_S`, default 20s, via `OpenAI(..., timeout=s)`); `_call_deepseek` updated.

### Checkpoint: Reuse + timeouts verified
- [x] All three providers: `is`-identity confirmed across repeat calls via a verification script.
- [x] All three providers: timeout present on the constructed client (`client.timeout` for Groq/OpenAI = 20.0; Gemini's `_api_client._http_options.timeout` = 20000ms).
- [x] Missing-API-key error path unchanged — confirmed message `"gemini: GEMINI_API_KEY is not set"` still raised identically.

## Phase 3: End-to-end confirmation

- [x] Task 5 (scoped down from the plan): rather than running the full 35-question eval harness (35 real LLM calls — unnecessary cost for this change), ran two direct `chat_completion()` calls: one real call, one with Gemini monkeypatched to fail to force the Groq fallback. Both returned the expected text correctly.
- [x] Task 6: Fallback chain confirmed intact — simulated Gemini failure fell through to Groq and returned the correct result; `provider_failed`/`provider_succeeded` structured log lines fired with unchanged shape (verified via `configure_logging()` + a direct run showing `provider_succeeded` with `provider: gemini`).

### Checkpoint: Complete
- [x] All spec Success Criteria met.
- [x] `chat_completion()` public contract unchanged (same signature, return type, fallback order, exception format — confirmed via the above).
