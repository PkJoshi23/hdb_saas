# Spec: LLM Client Latency & Timeout Hardening — V1

## Objective
Reduce per-request latency and eliminate an unbounded-hang risk in `backend/app/llm/client.py`, the module that calls Gemini, Groq, and DeepSeek in priority order for every `/ask`-style request.

Two concrete problems, both confirmed by direct inspection of this file and of each provider SDK's actual defaults (not assumed):

1. **No client reuse.** `_call_gemini`, `_call_groq`, and `_call_deepseek` each construct a brand-new SDK client object (`genai.Client(...)`, `Groq(...)`, `OpenAI(...)`) on every single call. Each constructor sets up its own HTTP connection pool, so every request pays fresh TCP/TLS handshake cost to the provider instead of reusing a warm connection.
2. **Inconsistent, and in one case absent, timeouts.** Checked each SDK's actual default (via Context7, not assumption):
   - **Gemini** (`google-genai`): no timeout at all by default — `HttpOptions.timeout` is `None` unless set explicitly, and the underlying httpx client is built with `httpx.Timeout(None)`. A hung Gemini call blocks the request indefinitely. This is the most serious gap, since Gemini is tried first and handles most requests.
   - **Groq**: defaults to 60s (`httpx.Timeout(60, connect=5.0)`) — reasonable, but not something this codebase chose; it's incidental.
   - **DeepSeek** (via the `openai` SDK): defaults to 600s (10 minutes) — far too long to let a single user-facing request hang before falling back to the next provider.

Success here means: every provider call has an explicit, deliberately-chosen timeout, and the SDK clients are constructed once and reused across requests, not once per call.

## What this does NOT address (confirmed out of scope)
- Reranking, retrieval quality, or `top_k` tuning — unrelated to this module.
- Streaming responses — a separate, larger change to the `/ask` response contract.
- The web-search fallback path's latency — different code path, not this file.
- Retry/backoff tuning — each SDK's existing retry defaults (Groq: 2, OpenAI: 2, Gemini: 5 attempts) are left as-is; changing them is a separate decision with its own tradeoffs (more retries = more latency on a struggling provider, not less).

## Current Behavior
See `backend/app/llm/client.py` lines 30-118: three `_call_*` functions, each importing its SDK lazily inside the function, constructing a fresh client with `api_key` read from `os.environ` every call, with no `timeout` argument passed to any constructor.

## New Behavior
- Each provider gets a module-level, lazily-initialized, cached client (mirroring the `_get_embedder()` / `_load_index()` caching pattern already used in `backend/app/rag/pipeline.py`), built once per process and reused on every subsequent call.
- Each provider call passes an explicit timeout:
  - Gemini: `http_options={"timeout": <ms>}` on `genai.Client(...)`.
  - Groq: `timeout=<seconds>` on `Groq(...)`.
  - DeepSeek: `timeout=<seconds>` on `OpenAI(...)`.
  - Timeout values are read from environment variables (`GEMINI_TIMEOUT_S`, `GROQ_TIMEOUT_S`, `DEEPSEEK_TIMEOUT_S`), each with a conservative hardcoded default (proposed: 20s for all three — generous for a chat-completion call on these models, short enough that a hung provider fails over to the next one within a reasonable total request time).
- A provider's timeout firing is treated exactly like today's existing failure path: caught, wrapped in `ProviderError`, logged via the existing `provider_failed` structured log line, and the loop moves to the next provider. No new exception-handling shape — each SDK already raises its own timeout exception as a subclass of the exception type each `_call_*` already catches (`Exception` for Gemini, `GroqError` for Groq, `OpenAIError` for DeepSeek) in the openai/groq cases, so **this must be verified for Gemini specifically**, see Open Questions.

## Boundaries
- **Always do:** Keep provider call signatures (`_call_gemini(messages, json_mode, temperature)` etc.) unchanged — only what's inside each function changes. Keep `chat_completion()`'s per-call `providers` list construction unchanged (needed for test patching, per the existing comment at line 134-137).
- **Ask first:** Changing any default model name or retry count; changing the provider priority order.
- **Never do:** Remove or weaken the existing try/except ProviderError wrapping; add a shared timeout/retry config that silently applies to all three providers identically if their SDKs' failure shapes actually differ (verify per-SDK, don't assume uniformity).

## Success Criteria
- [ ] A test (or manual check) confirms that two successive `chat_completion()` calls reuse the same client object per provider (`is` identity), not two different ones.
- [ ] Each of the three `_call_*` functions passes an explicit timeout to its SDK client constructor.
- [ ] A simulated hang/timeout on each provider (mocked) results in that provider's failure being caught and logged via the existing `provider_failed` path, and the loop proceeding to the next provider — confirmed for Gemini specifically, since its timeout exception type needs to be checked against the current bare `except Exception` in `_call_gemini` (already broad enough, but confirm the timeout error surfaces as expected rather than, e.g., hanging past the configured timeout due to a different code path for `http_options`).
- [ ] `backend/scripts/eval_rag.py` run end-to-end (not `--retrieval-only`) still produces unchanged faithfulness-relevant output for a small sample — confirms generation behavior is unaffected by the refactor.
- [ ] No behavior change to `chat_completion()`'s public contract: same return type, same fallback order, same exception message format on total failure.

## Open Questions
- Confirm Gemini's SDK raises a catchable exception (not a lower-level hang) when `http_options.timeout` is exceeded — needs a quick empirical check (e.g. an artificially tiny timeout like 1ms against a real or mocked endpoint) before trusting the broad `except Exception` catch in `_call_gemini`.
- Is 20s an acceptable default timeout per provider, given three providers in sequence could now take up to ~60s total in the worst case (all three hang)? Alternative: tighter timeouts (e.g. 10s) to bound total worst-case latency more aggressively. Needs a judgment call — propose 20s but open to adjustment.
