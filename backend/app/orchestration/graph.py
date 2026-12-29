"""LangGraph orchestration: routes one free-text question to the price
estimator, the policy search, or both - pausing (via LangGraph's interrupt)
to ask for any ML fields the question didn't state.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from app.llm.client import chat_completion
from app.ml.options import FLAT_MODELS, FLAT_TYPES, STOREY_RANGES, TOWNS
from app.ml.predictor import OPTIONAL_FIELDS, REQUIRED_FIELDS, predictor
from app.rag.answering import answer_policy_question
from app.trends.query import trends_store

logger = logging.getLogger(__name__)

ALL_PRICE_FIELDS = REQUIRED_FIELDS + [f for f in OPTIONAL_FIELDS if f in ("town", "asking_price")]
NUMERIC_FIELDS = {"floor_area_sqm", "asking_price"}

FIELD_META = {
    "postal_code": {"label": "Postal code", "type": "text"},
    "flat_type": {"label": "Flat type", "type": "select", "options": FLAT_TYPES},
    "storey": {"label": "Storey range", "type": "select", "options": STOREY_RANGES},
    "flat_model": {"label": "Flat model", "type": "select", "options": FLAT_MODELS},
    "floor_area_sqm": {"label": "Floor area (sqm)", "type": "number"},
    "remaining_lease": {"label": "Remaining lease (years)", "type": "number"},
    "town": {"label": "Town", "type": "select", "options": TOWNS},
}

# The model's first 6 features, in its own order - what the user confirms before pricing.
# Keyed by the same names predictor.py's required fields use (not the resolved/display names
# like storey_range or remaining_lease_years), so an edited answer can be applied straight back
# with no translation.
CONFIRM_FIELDS = ["flat_type", "flat_model", "floor_area_sqm", "storey", "remaining_lease", "town"]
_RESOLVED_KEY = {"storey": "storey_range", "remaining_lease": "remaining_lease_years"}

HISTORY_TURNS_LIMIT = 12  # messages, not turns - bounds how much context classify() sees

# InMemorySaver lost every paused thread (anything sitting at an interrupt(),
# including ones a client never resumes) on process restart, and never
# evicted anything, so memory for abandoned threads only grew. A SQLite file
# survives a restart, and _evict_stale_threads() below reclaims threads that
# have sat untouched past the TTL - both expired-looking and completed ones,
# since nothing resumes a "done" thread anyway.
CHECKPOINT_DB_PATH = Path(
    os.environ.get("ORCHESTRATION_CHECKPOINT_DB")
    or Path(__file__).resolve().parent.parent / "data" / "sessions" / "orchestration_checkpoints.sqlite"
)
CHECKPOINT_TTL_SECONDS = int(os.environ.get("ORCHESTRATION_CHECKPOINT_TTL_S", str(24 * 60 * 60)))


class SessionExpiredError(Exception):
    """resume() was called for a thread_id with no saved checkpoint - it was
    never started, already evicted by _evict_stale_threads(), or (before this
    module moved off InMemorySaver) lost to a process restart."""

CLASSIFY_SYSTEM_PROMPT = f"""You are the router for an HDB resale-flat assistant with three tools:
- a price estimator, needing: postal_code, flat_type, storey (a floor or range like "10 TO 12"),
  flat_model, floor_area_sqm, remaining_lease, and optionally town (worked out automatically from
  the postal code if not stated), asking_price (if the user names a price and asks whether it's a
  good deal, fair, or overpriced). The user confirms all of these (town included) on a review
  screen before the price is calculated, so it's fine to pass along your best-effort extraction.
- a policy search over HDB's eligibility, grant and procedure pages
- a price-trend lookup, showing which towns' resale prices are rising or cooling fastest over
  recent months - ONLY for questions that explicitly ask about change over time: which area is
  "trending", "hot", or has prices "going up"/"going down"/"rising"/"falling"/"increasing"/
  "decreasing". A generic question about price level - "what's the average resale price",
  "resale prices by town", "how much do flats cost" - is NOT a trend question even though it
  mentions price and no specific flat; it doesn't fit any of these three tools, so leave all
  three false for it rather than defaulting to the trend lookup.

You are given the conversation so far (if any) and the user's latest message. Using the
conversation for context, decide which tool(s) the latest message needs, extract the price
estimator's fields as they now stand, and rewrite the latest message into a standalone
question that doesn't depend on earlier context.

Carry forward price fields already established earlier in the conversation unless the
latest message changes them or the conversation has clearly moved on to a different,
unrelated flat - e.g. if the user already gave a flat type, size and lease and now just
says "what about this other postal code instead?", keep the earlier flat type, size and
lease and only change the postal code.

Respond with ONLY a JSON object, no other text, of this exact shape:

{{
  "needs_price": boolean,
  "needs_policy": boolean,
  "needs_trends": boolean,
  "standalone_question": string,
  "postal_code": string (6 digits) or null,
  "flat_type": one of {FLAT_TYPES} or null,
  "storey": string (e.g. "10 TO 12" or a floor number) or null,
  "town": one of {TOWNS} or null,
  "floor_area_sqm": number or null,
  "remaining_lease": string or number or null,
  "flat_model": string or null,
  "asking_price": number or null
}}

Only set a price field if it's been stated in the conversation, or maps unambiguously to
one of the listed values (e.g. "3-room" -> "3 ROOM"). Set needs_price true for any message
asking what a specific flat is worth, its price, or its resale value. Set needs_policy true
for any message about eligibility, grants, procedures, or other HDB policy. Set needs_trends
true ONLY for a message that explicitly asks about price change over time (trending, hot,
rising/falling/increasing/decreasing/going up/going down) - not for a generic question about
price level with no specific flat, which should leave needs_price, needs_policy and
needs_trends all false. Any combination of the three can be true.
"standalone_question" is only used for the policy search - make it the full question implied
by the latest message, with context filled in (e.g. "what grants could I claim?" after a
message about a flat at a given postal code -> "What grants can I claim buying that resale flat?")."""


class OrchestratorState(TypedDict):
    question: str
    history: list[dict]
    needs_price: bool
    needs_policy: bool
    needs_trends: bool
    price_fields: dict
    resolved_fields: dict | None
    price_result: dict | None
    price_error: str | None
    policy_result: dict | None
    policy_error: str | None
    trends_result: dict | None
    trends_error: str | None
    standalone_question: str


def _normalize_fields(fields: dict) -> dict:
    out = dict(fields)
    for field in NUMERIC_FIELDS:
        if out.get(field) is not None:
            try:
                out[field] = float(out[field])
            except (TypeError, ValueError):
                pass
    return out


def _format_history(history: list[dict]) -> str:
    lines = []
    for msg in history[-HISTORY_TURNS_LIMIT:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {msg.get('content', '')}")
    return "\n".join(lines)


def _classify(question: str, history: list[dict]) -> dict:
    history_text = _format_history(history)
    user_content = (
        f"Conversation so far:\n{history_text}\n\nLatest message: {question}"
        if history_text
        else f"Latest message: {question}"
    )

    try:
        return chat_completion(
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            json_mode=True,
            temperature=0,
        )
    except RuntimeError as e:
        # chat_completion already tried gemini, groq and deepseek in order -
        # this is a clean RuntimeError that /ask's own `except RuntimeError`
        # turns into a 503 (an unhandled exception's 500 would bypass
        # CORSMiddleware entirely). Re-raising with "Routing" framing just
        # distinguishes this failure from an answer-generation one in logs.
        raise RuntimeError(f"Routing is temporarily unavailable: {e}") from e


def classify(state: OrchestratorState) -> dict:
    try:
        parsed = _classify(state["question"], state.get("history") or [])
        fields = {
            field: parsed.get(field)
            for field in ALL_PRICE_FIELDS
            if parsed.get(field) not in (None, "")
        }
        standalone_question = parsed.get("standalone_question") or state["question"]
        # The policy-answer cache (app/rag/cache.py) is keyed on this rewritten text, not
        # on the user's raw message - logged here so a "why didn't my repeat question hit
        # the cache" investigation can compare the two directly instead of guessing.
        logger.info(
            "classified",
            extra={"extra_fields": {
                "question": state["question"],
                "standalone_question": standalone_question,
                "needs_price": bool(parsed.get("needs_price")),
                "needs_policy": bool(parsed.get("needs_policy")),
                "needs_trends": bool(parsed.get("needs_trends")),
            }},
        )
        return {
            "needs_price": bool(parsed.get("needs_price")),
            "needs_policy": bool(parsed.get("needs_policy")),
            "needs_trends": bool(parsed.get("needs_trends")),
            "price_fields": _normalize_fields(fields),
            "standalone_question": standalone_question,
        }
    except RuntimeError:
        raise
    except Exception as e:
        # _classify only raises RuntimeError itself, but a malformed `parsed`
        # shape (e.g. a field of the wrong type) would otherwise escape as a
        # bare TypeError/AttributeError - uncaught by main.py's `except
        # RuntimeError`, which means FastAPI's default 500 handler responds
        # without CORSMiddleware ever running. Normalizing to RuntimeError
        # keeps every classify() failure on the one error channel the API
        # layer already handles.
        logger.error("classify_failed", extra={"extra_fields": {"error": str(e)}})
        raise RuntimeError(f"Routing is temporarily unavailable: {e}") from e


def gather_missing_fields(state: OrchestratorState) -> dict:
    if not state.get("needs_price"):
        return {}

    fields = dict(state.get("price_fields") or {})
    missing = [f for f in REQUIRED_FIELDS if not fields.get(f)]
    if missing:
        answers = interrupt(
            {"missing_fields": [{"field": f, **FIELD_META[f]} for f in missing]}
        )
        fields.update(answers)
    return {"price_fields": _normalize_fields(fields)}


def _confirm_payload(resolved: dict, raw_fields: dict | None = None, error: str | None = None) -> dict:
    def value_for(f: str):
        raw = (raw_fields or {}).get(f)
        if raw not in (None, ""):
            return raw
        return resolved.get(_RESOLVED_KEY.get(f, f))

    return {
        "fields": [{"field": f, **FIELD_META[f], "value": value_for(f)} for f in CONFIRM_FIELDS],
        "address": resolved.get("address"),
        "warnings": [error] if error else (resolved.get("warnings") or []),
    }


def confirm_price_fields(state: OrchestratorState) -> dict:
    """Resolves the user's 6 price fields (flat type/model, floor area, storey, remaining lease,
    town) - deriving town live if it wasn't given - then pauses for the user to review and, if
    needed, correct them before anything is priced. A bad value - whether it's what the user
    first typed into the "missing details" form, or an edit made on this confirm screen itself -
    re-interrupts with the same fields (the user's own values echoed back) and the error as a
    warning, instead of ending the conversation on an unfixable error. Only a missing model file
    (not a bad value) ends it outright, since no resubmission can fix that."""
    if not state.get("needs_price"):
        return {}

    fields = dict(state.get("price_fields") or {})
    resolved: dict = {}
    error: str | None = None
    while True:
        if error is None:
            try:
                resolved = predictor.resolve_fields(fields)
            except FileNotFoundError as e:
                logger.error("confirm_price_fields_failed", extra={"extra_fields": {"error": str(e)}})
                return {"price_error": str(e)}
            except ValueError as e:
                logger.error("confirm_price_fields_failed", extra={"extra_fields": {"error": str(e)}})
                error = str(e)

        answers = interrupt({"confirm_fields": _confirm_payload(resolved, fields if error else None, error)})
        fields.update(_normalize_fields(answers))
        if error is None:
            # The fields just reviewed were already valid - re-resolve once to pick up any edit,
            # and only loop back to the confirm screen again if that edit broke something.
            try:
                resolved = predictor.resolve_fields(fields)
            except FileNotFoundError as e:
                logger.error("confirm_price_fields_failed", extra={"extra_fields": {"error": str(e)}})
                return {"price_error": str(e)}
            except ValueError as e:
                logger.error("confirm_price_fields_failed", extra={"extra_fields": {"error": str(e)}})
                error = str(e)
                continue
            return {"price_fields": fields, "resolved_fields": resolved}
        error = None


def run_predict_price(state: OrchestratorState) -> dict:
    if not state.get("needs_price"):
        return {}
    resolved = state.get("resolved_fields")
    if resolved is None:
        return {}  # confirm_price_fields already set price_error
    try:
        result = predictor.finalize(resolved)
        return {"price_result": result}
    except (FileNotFoundError, ValueError) as e:
        logger.error("predict_price_failed", extra={"extra_fields": {"error": str(e)}})
        return {"price_error": str(e)}


def run_answer_policy(state: OrchestratorState) -> dict:
    if not state.get("needs_policy"):
        return {}
    question = state.get("standalone_question") or state["question"]
    try:
        # raw_question lets answer_policy_question also check/store under the user's own
        # literal message - classify()'s rewrite of `question` isn't guaranteed identical
        # turn to turn (it sees more conversation history each time), so without this an
        # exact repeat of the same message can miss the cache. See answering.py's
        # _cache_keys().
        result = answer_policy_question(question, raw_question=state["question"])
        return {"policy_result": result}
    except (FileNotFoundError, RuntimeError) as e:
        logger.error("answer_policy_failed", extra={"extra_fields": {"error": str(e)}})
        return {"policy_error": str(e)}


def run_trends(state: OrchestratorState) -> dict:
    if not state.get("needs_trends"):
        return {}
    try:
        result = trends_store.trending_towns()
        return {"trends_result": result}
    except (FileNotFoundError, ValueError) as e:
        logger.error("run_trends_failed", extra={"extra_fields": {"error": str(e)}})
        return {"trends_error": str(e)}


def _build_checkpointer() -> SqliteSaver:
    CHECKPOINT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: FastAPI's sync `def` endpoints run each
    # request in a worker thread, so start()/resume() calls can land on
    # different threads than the one that opened this connection.
    # SqliteSaver serializes access itself with an internal lock.
    conn = sqlite3.connect(str(CHECKPOINT_DB_PATH), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def _build_activity_tracker() -> sqlite3.Connection:
    # A separate connection to the same file, rather than reusing
    # checkpointer.conn/checkpointer.lock - those are SqliteSaver's own
    # internal attributes, not part of its public API, and reaching into
    # them would tie this module to langgraph-checkpoint-sqlite's internal
    # layout instead of just the file format. SQLite handles multiple
    # connections to one file natively, so this costs nothing.
    conn = sqlite3.connect(str(CHECKPOINT_DB_PATH), check_same_thread=False)
    # Our own table, in the same file, tracking when each thread was last
    # touched - the checkpoints/writes tables SqliteSaver owns don't expose a
    # plain "last active" column to filter on without deserializing every
    # checkpoint blob.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS thread_activity ("
        "thread_id TEXT PRIMARY KEY, last_seen REAL NOT NULL)"
    )
    conn.commit()
    return conn


_activity_lock = threading.Lock()


def _touch_thread(thread_id: str) -> None:
    with _activity_lock:
        activity_conn.execute(
            "INSERT INTO thread_activity (thread_id, last_seen) VALUES (?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET last_seen = excluded.last_seen",
            (thread_id, time.time()),
        )
        activity_conn.commit()


def _evict_stale_threads() -> None:
    """Reclaims threads untouched for longer than CHECKPOINT_TTL_SECONDS -
    whether they're still paused at an interrupt() a client abandoned, or
    long finished - so the checkpoint DB doesn't grow without bound. Runs
    opportunistically at the start of every start() call rather than on a
    background schedule, since this app has no scheduler/worker process."""
    cutoff = time.time() - CHECKPOINT_TTL_SECONDS
    with _activity_lock:
        stale = [
            row[0]
            for row in activity_conn.execute(
                "SELECT thread_id FROM thread_activity WHERE last_seen < ?", (cutoff,)
            )
        ]
    for thread_id in stale:
        checkpointer.delete_thread(thread_id)
        with _activity_lock:
            activity_conn.execute("DELETE FROM thread_activity WHERE thread_id = ?", (thread_id,))
            activity_conn.commit()
    if stale:
        logger.info("evicted_stale_threads", extra={"extra_fields": {"count": len(stale)}})


def _build_graph():
    # Default RetryPolicy retries transient failures (connection errors, 5xx
    # HTTP responses from OneMap or an LLM provider) but - per its
    # default_retry_on - never retries ValueError/RuntimeError/OSError
    # (FileNotFoundError included), which is exactly the set these nodes
    # already turn into price_error/policy_error or a routing RuntimeError.
    # So this only adds resilience for the transient case; it doesn't mask
    # the business-logic errors handled above.
    io_retry = RetryPolicy()

    builder = StateGraph(OrchestratorState)
    builder.add_node("classify", classify, retry=io_retry)
    builder.add_node("gather_missing_fields", gather_missing_fields)
    builder.add_node("confirm_price_fields", confirm_price_fields, retry=io_retry)
    builder.add_node("predict_price", run_predict_price, retry=io_retry)
    builder.add_node("answer_policy", run_answer_policy, retry=io_retry)
    builder.add_node("run_trends", run_trends, retry=io_retry)
    builder.add_edge(START, "classify")
    builder.add_edge("classify", "gather_missing_fields")
    # confirm_price_fields (which pauses for the user's review), answer_policy and run_trends
    # don't depend on each other's output - fanning out to all three from here, rather than
    # chaining them, lets LangGraph run them concurrently, so neither the policy answer nor the
    # trend lookup is held up waiting on the user to confirm their flat's details.
    builder.add_edge("gather_missing_fields", "confirm_price_fields")
    builder.add_edge("gather_missing_fields", "answer_policy")
    builder.add_edge("gather_missing_fields", "run_trends")
    builder.add_edge("confirm_price_fields", "predict_price")
    builder.add_edge("predict_price", END)
    builder.add_edge("answer_policy", END)
    builder.add_edge("run_trends", END)
    return builder.compile(checkpointer=checkpointer)


checkpointer = _build_checkpointer()
activity_conn = _build_activity_tracker()
graph = _build_graph()


def _to_response(result: dict) -> dict:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        response: dict = (
            {"status": "needs_input", "missing_fields": payload["missing_fields"]}
            if "missing_fields" in payload
            else {"status": "needs_confirmation", "confirm_fields": payload["confirm_fields"]}
        )
        # answer_policy and run_trends run in parallel with confirm_price_fields (see
        # _build_graph), so their results can already be in by the time confirm_price_fields
        # pauses - show them right away rather than making the user wait for all three.
        if result.get("policy_result") is not None:
            response["policy"] = result["policy_result"]
        elif result.get("policy_error"):
            response["policy"] = {"error": result["policy_error"]}
        if result.get("trends_result") is not None:
            response["trends"] = result["trends_result"]
        elif result.get("trends_error"):
            response["trends"] = {"error": result["trends_error"]}
        return response

    response: dict = {"status": "done"}
    if result.get("price_result") is not None:
        response["price"] = result["price_result"]
    elif result.get("price_error"):
        response["price"] = {"error": result["price_error"]}

    if result.get("policy_result") is not None:
        response["policy"] = result["policy_result"]
    elif result.get("policy_error"):
        response["policy"] = {"error": result["policy_error"]}

    if result.get("trends_result") is not None:
        response["trends"] = result["trends_result"]
    elif result.get("trends_error"):
        response["trends"] = {"error": result["trends_error"]}

    return response


def start(question: str, thread_id: str, history: list[dict] | None = None) -> dict:
    _evict_stale_threads()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: OrchestratorState = {
        "question": question,
        "history": history or [],
        "needs_price": False,
        "needs_policy": False,
        "needs_trends": False,
        "price_fields": {},
        "resolved_fields": None,
        "price_result": None,
        "price_error": None,
        "policy_result": None,
        "policy_error": None,
        "trends_result": None,
        "trends_error": None,
        "standalone_question": "",
    }
    _touch_thread(thread_id)
    result = graph.invoke(initial_state, config=config)
    return _to_response(result)


def resume(thread_id: str, answers: dict) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    # Command(resume=...) on a thread_id with no saved checkpoint (never
    # started, already evicted, or just made up by a client) raises a bare
    # KeyError from deep inside the pregel loop rather than failing cleanly -
    # checked for up front so callers get one well-typed exception instead.
    if checkpointer.get_tuple(config) is None:
        raise SessionExpiredError(f"No session found for thread_id {thread_id!r}")
    _touch_thread(thread_id)
    result = graph.invoke(Command(resume=answers), config=config)
    return _to_response(result)
