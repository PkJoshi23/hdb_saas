"""Exact-match (not semantic) cache for answer_policy_question() results.

A cosine-similarity cache was tried and dropped: short HDB questions that
differ by one entity word (singles/couples, new/resale) can score HIGHER
similarity than real paraphrases, so no threshold is safe.

Two caches, different TTLs: answer_cache (hdb answers, no TTL - they stay
correct) and web_answer_cache (web answers, TTL_SECONDS - can go stale).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
MAX_ENTRIES = 500
TTL_SECONDS = 24 * 60 * 60  # 1 day - short enough that rate/index changes don't go stale for long


def _normalize(question: str) -> str:
    text = question.strip().lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


class AnswerCache:
    """Exact-match question/answer cache, persisted as a JSON file.
    ttl_seconds=None means entries never expire."""

    def __init__(self, path: Path, ttl_seconds: float | None = None):
        self.path = path
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries: dict[str, dict] | None = None

    def _load(self) -> None:
        if self._entries is not None:
            return
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._entries = json.load(f)
            except (json.JSONDecodeError, OSError):
                # A corrupt cache file shouldn't crash answering - treat as empty.
                self._entries = {}
        else:
            self._entries = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then atomically replace, so a crash mid-write
        # can't leave a truncated cache file.
        fd, tmp_path = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._entries, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.path)
        except Exception:
            os.unlink(tmp_path)
            raise

    def lookup(self, question: str) -> dict | None:
        with self._lock:
            self._load()
            key = _normalize(question)
            entry = self._entries.get(key)
            if self.ttl_seconds is None:
                return entry
            if entry is None:
                return None
            if time.time() - entry.get("cached_at", 0) > self.ttl_seconds:
                return None
            return entry["result"]

    def store(self, question: str, result: dict) -> None:
        with self._lock:
            self._load()
            key = _normalize(question)
            self._entries[key] = (
                result if self.ttl_seconds is None else {"result": result, "cached_at": time.time()}
            )
            if len(self._entries) > MAX_ENTRIES:
                # dicts preserve insertion order - drop the oldest (FIFO eviction)
                for old_key in list(self._entries.keys())[: len(self._entries) - MAX_ENTRIES]:
                    del self._entries[old_key]
            self._save()


# Scoped to source == "hdb" answers - see module docstring for why no TTL.
answer_cache = AnswerCache(CACHE_DIR / "answer_cache.json", ttl_seconds=None)

# Scoped to source == "web" answers - see module docstring for why TTL_SECONDS.
web_answer_cache = AnswerCache(CACHE_DIR / "web_answer_cache.json", ttl_seconds=TTL_SECONDS)
