# Spec: Rate Limiting — V1

## Objective

The audit found no rate limiting anywhere, and `app/llm/client.py`'s own comments document the actual constraint this is protecting: Groq's free tier caps at 100 requests/day. With the shared API key now in place (`spec/SPEC-api-key-access-control.md`), anonymous scripts can no longer reach these endpoints without the key - but anyone with the key (i.e. the deployed frontend's own users) still has no per-requester cap, so a burst of traffic, or one person refreshing/retrying aggressively, can still exhaust the day's quota for everyone else before a human notices.

V1 adds a request-rate cap per client, on the same quota-consuming endpoints the access-control spec covers, so a spike degrades (via a clean 429) instead of silently burning through all three LLM providers' and OneMap's free-tier quota.

**Known limitation, stated up front**: this app runs as a single process today (`uvicorn ... --reload`, no multi-worker config found in the repo). An in-memory rate limiter's counters live in that one process's memory - correct for the current deployment, but it would silently stop being a real limit (each worker gets its own counter) if this is ever run with multiple uvicorn workers or multiple instances behind a load balancer, without a shared store (Redis etc.). That's flagged as an explicit Out of Scope item, not something this V1 tries to solve.

## Tech Stack

- `slowapi` (new dependency - not currently installed; confirmed via `pip`/import check). Thin FastAPI/Starlette wrapper around the same rate-limiting approach as Flask-Limiter, in-memory storage by default - no Redis/DB needed, consistent with this project having neither.

## Commands

```
# from backend/, after adding slowapi to requirements.txt:
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8010
```

## Project Structure

```
backend/app/main.py        -> Limiter setup, decorators on the quota-consuming endpoints
backend/requirements.txt    -> add slowapi
```

## Code Style

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)

@app.post("/ask-policy", ..., dependencies=[Depends(require_api_key)])
@limiter.limit("10/minute; 50/day")
def ask_policy(request: Request, req: AskPolicyRequest) -> AskPolicyResponse:
    ...
```

- Keyed by client IP (`get_remote_address`) - the shared API key is the same for every legitimate caller (it identifies "this is the real frontend," not "this is user X"), so it can't distinguish one heavy user from another; IP is the best available signal without building real per-user accounts (out of scope, same reasoning as the access-control spec).
- The 429 handler must return a clean JSON error, not an unhandled exception - matching this codebase's own documented convention (`main.py`'s existing comments: an unhandled 500 bypasses `CORSMiddleware` and shows the browser a bare CORS error instead of a real message).

## Testing Strategy

No pytest in this repo (consistent with the rest of the backend). Manual verification:
1. Send requests past the per-minute limit on one endpoint from a script; confirm a clean 429 with a `Retry-After`-style message, not a 500/CORS error.
2. Confirm `/health` is unaffected (no limit).
3. Confirm a normal, non-abusive chat session in the browser preview never hits the limit.

## Boundaries

- **Always do:** return 429 (not 500) when a limit is hit. Keep `/health` unlimited.
- **Ask first:** adding `slowapi` as a new dependency (flagging it here since the prior spec's Boundaries treated new dependencies as needing explicit sign-off) - this spec proposes it, final say is yours. The exact limit numbers (proposed below) are also a real judgment call, not a technical detail - confirm or adjust them during spec review.
- **Never do:** rate-limit `/health`. Let a rate-limit failure itself (e.g. the in-memory store erroring) take down a request that would otherwise succeed - fail open, not closed, if the limiter itself breaks.

## Proposed limits (open for adjustment)

Sized against Groq's 100/day free-tier cap, leaving headroom for Gemini/DeepSeek fallback traffic and multiple legitimate users sharing one deployment:
- `/ask`, `/ask/resume`, `/ask-policy`: **10/minute, 50/day** per IP (these are the LLM-calling endpoints - the actual quota-limited resource).
- `/predict-price`, `/postal-code`: **20/minute, 200/day** per IP (no LLM call; `/postal-code` hits OneMap's own free tier, not Groq's, but a cap is still worth having - a wider one since it's a different quota and a lower-cost call than an LLM generation).

## Success Criteria

- Exceeding a limit on any covered endpoint returns 429 with a clear message, not a 500 or a CORS error.
- `/health` is never rate-limited.
- Normal usage (one person chatting, a handful of price checks) never hits a limit in practice.
- `requirements.txt` updated; `.env.example` unchanged (no new config needed - limits are hardcoded constants per the Code Style above, matching this project's convention of hardcoding tuning values like `RRF_K` and `CHUNK_SIZE` in `pipeline.py` rather than env-configuring every constant).

## Out of Scope (Deferred)

- Multi-worker/multi-instance-safe limiting (Redis-backed `slowapi` storage) - not needed until this app actually runs as more than one process; flagged as a known gap if that changes.
- Per-API-key or per-user limiting - no real user identity exists (see access-control spec's own scope decision); IP is the available proxy for V1.
- Making the limit numbers themselves configurable via `.env` - hardcoded constants are enough at this scale; revisit if they need tuning without a redeploy.

## Open Questions

1. Are the proposed limit numbers (10/min + 50/day for LLM endpoints, 20/min + 200/day for the others) right, or should they be tighter/looser?
2. OK to add `slowapi` as a new dependency?
