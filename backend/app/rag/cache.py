"""Cache for answer_policy_question() results, keyed on a normalized form of
the question text.

This started as a cosine-similarity "semantic" cache, but testing showed
that's unsafe for this domain: short HDB eligibility questions that differ
by exactly one entity word (singles/couples, 4-room/5-room, resale/new,
Yishun/Tampines) can score HIGHER cosine similarity with bge-small-en-v1.5
than some genuinely-equivalent paraphrasings do - e.g. "bank loan...resale
flat" vs the same question reworded = 0.986 similarity, but vs "...new
flat" (a real entity swap that changes the answer) = 0.952. No similarity
threshold separates those cases, and a lexical/Jaccard overlap check
doesn't either (swapping one word out of a short sentence barely changes
overall token overlap).

So this caches on exact-match-after-normalization instead: a false hit is
impossible unless the text is a repeat modulo case/punctuation/whitespace.
That still covers the common case for an FAQ-style chatbot - the same or
near-identical question asked by different users, including the three
example-question buttons the UI already offers verbatim - without any risk
of confidently serving a wrong eligibility or loan answer.

Two independent caches are kept, because they don't expire the same way:
`answer_cache` (ttl_seconds=None) holds "hdb"-sourced answers, which come
from static local docs and stay correct indefinitely. `web_answer_cache`
(ttl_seconds=TTL_SECONDS) holds web-fallback answers, which reflect
time-sensitive info (loan rates, indices, procedural changes) and must
expire rather than being kept forever.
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
    """Exact-match (after normalization) question/answer cache, persisted as
    a single JSON file. With ttl_seconds=None, entries never expire. With a
    numeric ttl_seconds, each entry carries a "cached_at" timestamp and is
    treated as a miss once older than that."""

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
                # A corrupt or unreadable cache file (e.g. from a crash mid-write
                # before this file got atomic saves, or disk-level corruption)
                # must not crash policy-question answering - treat it as an
                # empty cache. The next successful store() overwrites it with a
                # valid file.
                self._entries = {}
        else:
            self._entries = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file in the same directory, then atomically replace the
        # real file - os.replace is atomic on the same filesystem (both POSIX and
        # Windows), so a crash or interruption mid-write leaves either the old
        # file or the fully-written new one intact, never a truncated hybrid.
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
