"""Multi-provider chat-completion client.

chat_completion() tries Gemini, then Groq, then DeepSeek, in that priority
order, so one provider's quota exhaustion (Groq's free tier caps at 100
requests/day, hit repeatedly in testing) doesn't take down the whole app.
Each _call_* adapter below isolates its own SDK's request/response shape and
exception types, and raises only ProviderError - nothing outside this file
touches a provider SDK object directly.
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)


class ProviderError(Exception):
    """One provider's call failed. Wraps the underlying SDK exception so
    callers never need to import provider-specific exception types."""

    def __init__(self, provider: str, cause: Exception):
        self.provider = provider
        self.cause = cause
        super().__init__(f"{provider}: {cause}")


_clients: dict[str, object] = {}


def _cached_client(name: str, build_fn):
    """Builds a provider's SDK client once per process and reuses it after - building
    one opens its own HTTP connection pool, so doing this per request paid a fresh
    handshake every call. `build_fn` does whatever that provider's SDK and env vars
    need, and may itself raise ProviderError directly (e.g. for a missing key); any
    other exception it raises is wrapped in one here, so a bad timeout value or an
    SDK validation error - happening once, outside a provider's own _call_* try/except
    - still comes out as ProviderError instead of escaping chat_completion()'s
    fallback loop entirely."""
    if name not in _clients:
        try:
            _clients[name] = build_fn()
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(name, e) from e
    return _clients[name]


def _get_gemini_client():
    def build():
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ProviderError("gemini", RuntimeError("GEMINI_API_KEY is not set"))
        timeout_s = float(os.environ.get("GEMINI_TIMEOUT_S", "20"))
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )

    return _cached_client("gemini", build)


def _call_gemini(messages: list[dict], json_mode: bool, temperature: float) -> str:
    from google.genai import types

    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    user_parts = [m["content"] for m in messages if m["role"] != "system"]

    config_kwargs: dict = {"temperature": temperature}
    if system_parts:
        config_kwargs["system_instruction"] = "\n\n".join(system_parts)
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    client = _get_gemini_client()
    try:
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents="\n\n".join(user_parts),
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = response.text
    except Exception as e:
        # Gemini's SDK exception hierarchy isn't one we've pinned down as
        # precisely as Groq's/OpenAI's - catch broadly here since this
        # adapter's whole job is "never let a provider-specific failure
        # escape as anything but ProviderError".
        raise ProviderError("gemini", e) from e

    if not text:
        raise ProviderError("gemini", RuntimeError("empty response"))
    return text


def _get_groq_client():
    def build():
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ProviderError("groq", RuntimeError("GROQ_API_KEY is not set"))
        timeout_s = float(os.environ.get("GROQ_TIMEOUT_S", "20"))
        return Groq(api_key=api_key, timeout=timeout_s)

    return _cached_client("groq", build)


def _call_groq(messages: list[dict], json_mode: bool, temperature: float) -> str:
    from groq import GroqError

    client = _get_groq_client()

    kwargs: dict = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        completion = client.chat.completions.create(
            # llama-3.3-70b-versatile is no longer reachable on free Groq API
            # keys (404'd in testing - Groq's Llama models now require an
            # Enterprise plan). openai/gpt-oss-120b is the current best
            # general-purpose chat model on Groq's free Developer tier.
            model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
    except GroqError as e:
        raise ProviderError("groq", e) from e

    return completion.choices[0].message.content


def _get_deepseek_client():
    def build():
        from openai import OpenAI

        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ProviderError("deepseek", RuntimeError("DEEPSEEK_API_KEY is not set"))
        timeout_s = float(os.environ.get("DEEPSEEK_TIMEOUT_S", "20"))
        return OpenAI(api_key=api_key, base_url="https://api.deepseek.com", timeout=timeout_s)

    return _cached_client("deepseek", build)


def _call_deepseek(messages: list[dict], json_mode: bool, temperature: float) -> str:
    from openai import OpenAIError

    client = _get_deepseek_client()

    kwargs: dict = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        completion = client.chat.completions.create(
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
    except OpenAIError as e:
        raise ProviderError("deepseek", e) from e

    return completion.choices[0].message.content


def chat_completion(
    messages: list[dict], *, json_mode: bool = False, temperature: float = 0.1
) -> str | dict:
    """Try each provider in priority order (gemini, groq, deepseek).

    Returns the first provider's raw text, or - when json_mode is True - the
    first provider's response that both succeeds AND parses as JSON (a
    provider that responds but returns malformed JSON is treated as that
    provider's failure, not handed back as-is, so a flaky JSON mode on one
    provider doesn't take priority over a working one further down the
    chain). Raises RuntimeError, naming every provider's failure, only if
    all three are exhausted.
    """
    # Built fresh on every call (not a module-level constant) so tests can
    # patch _call_gemini/_call_groq/_call_deepseek by name and have it take
    # effect - a module-level tuple would capture the original functions at
    # import time and ignore later patches.
    providers = [
        ("gemini", _call_gemini),
        ("groq", _call_groq),
        ("deepseek", _call_deepseek),
    ]
    failures: list[str] = []

    for name, call in providers:
        try:
            text = call(messages, json_mode, temperature)
        except ProviderError as e:
            logger.warning("provider_failed", extra={"extra_fields": {"provider": name, "error": str(e)}})
            failures.append(str(e))
            continue

        if not json_mode:
            logger.info("provider_succeeded", extra={"extra_fields": {"provider": name}})
            return text

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning("provider_failed", extra={"extra_fields": {"provider": name, "error": f"malformed JSON response ({e})"}})
            failures.append(f"{name}: malformed JSON response ({e})")
            continue
        logger.info("provider_succeeded", extra={"extra_fields": {"provider": name}})
        return parsed

    raise RuntimeError(
        "Answer generation is temporarily unavailable - all providers failed: "
        + "; ".join(failures)
    )
