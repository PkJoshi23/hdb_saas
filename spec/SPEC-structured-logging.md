# Spec: Structured Request Logging — V1

## Objective

The audit flagged "no structured per-request logging/tracing." Looking at the actual code:

- `main.py` has `logging.getLogger(__name__)` and exactly two `logger.warning(...)` calls (both at startup, for a missing model/index file). There's no `logging.basicConfig()` anywhere, so these go out via Python's default last-resort handler - unformatted, to stderr.
- **There is no per-request logging at all.** Nothing logs which endpoint was hit, how long it took, or whether it succeeded.
- **Worse, found while reading this for the spec**: every endpoint's own `except FileNotFoundError`/`except RuntimeError` block (`/predict-price`, `/postal-code`, `/ask-policy`, `/ask`, `/ask/resume`) converts the exception straight to an `HTTPException` with **no log call at all**. A total LLM-provider outage (all three API keys dead, quota exhausted) today returns a 503 to the user and leaves **zero trace** server-side - you'd only find out from a user complaint, never from the logs. This is the single biggest gap this spec fixes.
- `llm/client.py`'s `chat_completion()` tries Gemini → Groq → DeepSeek and silently swallows each failure into a `failures` list that's only ever seen if *all three* fail (concatenated into the final `RuntimeError`, which - per the point above - isn't even logged today). Which provider actually answered a successful request is also never recorded anywhere.

V1 adds: a JSON log formatter (so logs are machine-parseable, not prose), a request-logging middleware (one line per HTTP request: method, path, status, latency, client IP, a per-request id), logging of the currently-silent exception-to-503 paths in `main.py`, and logging of provider selection/failure in `chat_completion()`. No tracing/APM integration (e.g. OpenTelemetry) - that's a bigger, separate decision or dependency than "we have no log of what just happened," which is the actual gap here.

## Tech Stack

No new dependency. Python's stdlib `logging` + `json`, same pattern as everything else in this codebase (plain functions, no frameworks beyond what's already imported).

## Commands

Unchanged. Logs go to stderr by default (uvicorn's own behavior today); no new log-shipping/aggregation setup - that's infra, out of scope.

## Project Structure

```
backend/app/logging_config.py   -> NEW: JsonFormatter + a configure_logging() call,
                                      invoked once from main.py at import time
backend/app/main.py             -> call configure_logging(); add a request-logging
                                      middleware; add logger.warning/.error calls to
                                      the 5 existing except-blocks that currently log
                                      nothing before converting to HTTPException
backend/app/llm/client.py       -> log each provider attempt's outcome (success/
                                      failure) in chat_completion()
```

## Code Style

```python
# app/logging_config.py
import json
import logging
import sys


class JsonFormatter(logging.Formatter):
    """One JSON object per line - stdlib logging's own formatter just does
    string interpolation, so this is a small subclass rather than a new
    dependency (python-json-logger etc.) for something this simple."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # extra={...} fields passed to logger.info/.warning/etc. land on the
        # record as attributes - this is how request_id, latency_ms etc. get
        # into the JSON line without hand-building a dict at every call site.
        for key, value in record.__dict__.get("extra_fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
```

```python
# app/main.py - request-logging middleware
import time
import uuid

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = round((time.monotonic() - start) * 1000, 1)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request",
        extra={"extra_fields": {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
            "client_ip": get_remote_address(request),
        }},
    )
    return response
```

```python
# app/main.py - one of the 5 except-blocks, logging before converting
except RuntimeError as e:
    logger.error("ask_policy_failed", extra={"extra_fields": {"error": str(e)}})
    raise HTTPException(status_code=503, detail=str(e))
```

```python
# app/llm/client.py - inside chat_completion()'s loop
for name, call in providers:
    try:
        text = call(messages, json_mode, temperature)
    except ProviderError as e:
        logger.warning("provider_failed", extra={"extra_fields": {"provider": name, "error": str(e)}})
        failures.append(str(e))
        continue
    logger.info("provider_succeeded", extra={"extra_fields": {"provider": name}})
    ...
```

## Testing Strategy

No pytest in this repo. Manual verification via `FastAPI TestClient` (same pattern used for the access-control/rate-limiting work):
1. Hit `/health` (or any endpoint) and capture stderr; confirm one JSON line per request, with `method`, `path`, `status_code`, `duration_ms`, `client_ip`, `request_id` all present and well-typed.
2. Confirm the response carries an `X-Request-ID` header matching the logged `request_id`.
3. Mock `predictor.predict` to raise `FileNotFoundError`; confirm `/predict-price`'s 503 is now accompanied by a logged error line (today: nothing).
4. Mock `chat_completion`'s provider adapters so one fails and the next succeeds; confirm a `provider_failed` line for the first and a `provider_succeeded` line for the second.
5. Run `eval_rag.py --retrieval-only` once after the change to confirm it still runs clean (this touches shared code paths, even though eval behavior itself shouldn't change).

## Boundaries

- **Always do:** every exception that currently gets silently converted to an `HTTPException` in `main.py` must log first - this is the specific, concrete gap this spec exists to close.
- **Ask first:** nothing new here - no dependency, no log-shipping/aggregation infra, no sampling/rate-limiting of the logs themselves.
- **Never do:** log the full question/answer text by default at INFO level - HDB policy questions aren't typically sensitive, but logging full user-submitted free text indiscriminately is still worth a deliberate choice, not a default; V1 logs lengths/metadata (provider, cache hit/miss, status, latency), not raw question/answer content. Never log API keys or the `X-API-Key` header value.

## Success Criteria

- Every HTTP request produces exactly one structured (JSON) log line with method, path, status code, latency, client IP, and a request id; the same request id comes back as an `X-Request-ID` response header.
- Every one of the 5 existing `except ... raise HTTPException(503, ...)` blocks in `main.py` logs before raising - verified by the mocked-failure test above actually showing a log line where today there is none.
- `chat_completion()` logs each provider's outcome (succeeded, or failed and why) - verified by the fallback test above.
- No raw question/answer text or secrets appear in any log line.

## Out of Scope (Deferred)

- OpenTelemetry / distributed tracing, log shipping to a hosted platform (Datadog, Grafana Loki, etc.) - this is "add visibility where there currently is none," not a full observability stack; revisit if/when this is deployed somewhere that benefits from one.
- Logging cache hit/miss specifically in `answer_cache.py` - the provider logging above already gives a reasonable proxy (no `provider_succeeded`/`provider_failed` lines logged for that request implies a cache hit, since `answer_policy_question()` returns early before calling `chat_completion()`); a dedicated cache-hit log line can be added later if that proxy turns out insufficient.
- Sampling/rotation/retention policy for the logs themselves - infra concern, not this app's code.

## Open Questions

None.
