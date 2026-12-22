# Spec: Shared API Key Access Control — V1

## Objective

The RAG/ML pipeline audit found `/ask`, `/ask-policy`, and `/predict-price` completely open — anyone who can reach the deployed backend URL can call them directly, with CORS as the only (and easily bypassed, since CORS is a browser-enforced check, not a server one) restriction. This burns LLM provider quota (Groq's free tier caps at 100 requests/day, per `client.py`'s own comments) and OneMap quota on traffic that never went through the actual frontend.

V1 adds a shared secret key, required on every request to the three endpoints above, checked server-side in FastAPI. The deployed frontend sends it automatically; the health check stays open (useful for uptime monitoring without a key).

**Known limitation, stated up front, not hidden**: this is a single-page public web app with no login system and no database (confirmed in README - "No database"). A shared key sent by client-side JavaScript is visible to anyone who opens their browser's network tab while using the real frontend - so this stops anonymous scripts/scrapers that never load the frontend at all, but does **not** stop a determined individual who inspects the deployed site's own requests and copies the key out. That's the realistic bar for a backend with no user accounts: raising the cost of casual abuse, not eliminating it. True per-user restriction would need real accounts + a database, which is explicitly out of scope here (see Out of Scope below).

## Tech Stack

- Backend: FastAPI (existing). No new dependency needed - a `Header()` dependency is built into FastAPI/Starlette.
- Frontend: Next.js (existing). One `fetch()` header addition in `frontend/src/lib/api.ts`.

## Commands

```
# backend, from backend/:
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
# frontend, from frontend/:
npm run dev
```

## Project Structure

No new files. Changes land in:
```
backend/app/main.py        -> add the key-check dependency, apply to /ask, /ask-policy, /predict-price
backend/.env.example       -> document API_SHARED_KEY
backend/.env                -> (not committed) the real key goes here
frontend/src/lib/api.ts     -> send the key header on every request
frontend/.env.example       -> document NEXT_PUBLIC_API_KEY (new file if one doesn't exist - check first)
.gitignore                  -> confirm frontend/.env.local is already ignored (likely already covered by existing .env/.env.local patterns)
```

## Code Style

```python
# backend/app/main.py
from fastapi import Header, HTTPException

API_KEY = os.environ.get("API_SHARED_KEY")

def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid API key")

@app.post("/ask-policy", response_model=AskPolicyResponse, dependencies=[Depends(require_api_key)])
def ask_policy(req: AskPolicyRequest) -> AskPolicyResponse:
    ...
```

- `API_KEY` unset (e.g. local dev with no `.env` entry) means the check is a no-op - matches this codebase's existing pattern of every other optional credential (`GEMINI_API_KEY`, `ONEMAP_EMAIL`, etc.) degrading gracefully rather than hard-failing when absent, documented in `.env.example`'s own comments.
- `/health` stays undecorated - no key required, so uptime checks keep working.

## Testing Strategy

No pytest in this repo (consistent with the rest of the backend). Manual verification:
1. With `API_SHARED_KEY` unset: existing behavior unchanged, all endpoints work with no header (regression check against current behavior).
2. With it set: a request with the correct header succeeds; one with a missing/wrong header gets a clean 401 (not a CORS-masking 500 - matches the existing convention documented throughout `pipeline.py`/`main.py` comments about why unhandled exceptions must be avoided).
3. Frontend smoke test: load the app in the browser preview, send a chat message, confirm it still works end-to-end with the key wired in on both sides.

## Boundaries

- **Always do:** keep `/health` key-free. Keep the no-op-when-unset behavior so local dev isn't broken by default.
- **Ask first:** committing any real key value anywhere (`.env.example` gets a placeholder/comment only, never a real value, same as every other credential in that file already).
- **Never do:** log the key value. Put the key in a URL/query string (headers only, per this project's existing privacy conventions). Treat this as a replacement for real user auth - it isn't one.

## Success Criteria

- `/ask`, `/ask-policy`, `/predict-price` return 401 when `API_SHARED_KEY` is set and the request's `X-API-Key` header is missing or wrong.
- `/health` requires no key, always.
- With `API_SHARED_KEY` unset, behavior is identical to today (no breakage for anyone running this locally without setting it up).
- The deployed frontend sends the header automatically on every call through the existing centralized `fetch()` wrapper in `api.ts` - no per-call-site changes needed there.
- `.env.example` (both backend and frontend) documents the new var with no real value.

## Out of Scope (Deferred)

- Real per-user accounts, login, sessions - needs a database this project doesn't have; a genuinely separate, much larger V2 if ever wanted.
- Per-key rate limiting / usage tracking - that's the separate "rate limiting" step already queued in the production-readiness list; this spec only gates *whether* a request gets in, not how many.
- Key rotation tooling - one static key for V1, manual rotation (change `.env`, redeploy) is enough at this scale.
- Restricting CORS to the real deployed origin instead of `localhost:\d+` - genuinely needed before going live, but it's an orthogonal deploy-config change (the actual production domain isn't decided yet) rather than part of *this* access-control mechanism; flagging it here so it isn't forgotten, not folding it into this change.

## Open Questions

1. Confirmed in this conversation: shared-key approach, not per-user accounts. Noting it here so the spec's own record matches the decision.
