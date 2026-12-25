"""Answers a policy question from retrieve()'s hits via multi-provider LLM
generation, falling back to a web search + LLM summary when HDB's own docs
don't cover the question."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal, TypedDict

from app.llm.client import chat_completion
from app.rag.cache import answer_cache, web_answer_cache
from app.rag.index import INDEX_DIR
from app.rag.retrieval import retrieve

logger = logging.getLogger(__name__)


class AnswerSource(TypedDict):
    """One entry in a PolicyAnswer's "sources" list. url is None when
    HDB_SOURCE_URLS has no entry for that document (see HDB_SOURCE_URLS) or
    when the source is a web search result without an http(s) link."""

    title: str
    url: str | None


class PolicyAnswer(TypedDict):
    """Return shape of answer_policy_question() / _answer_from_web() - also
    the shape main.py's AskPolicyResponse model validates /ask-policy's
    response against, so the two must be kept in sync by hand."""

    answer: str
    sources: list[AnswerSource]
    source: Literal["hdb", "web"]


# Canonical hdb.gov.sg URL for each file in data/hdb_docs/, keyed by filename stem.
# Found via each page's own self-referencing nav/anchor link (preserved by Docling),
# not guessed - see each doc's own markdown for the matching link, or ask again if a
# doc is renamed or added. A source with no entry here is still shown, just not linked.
HDB_SOURCE_URLS = {
    "Conditions After Buying a New Flat": "https://www.hdb.gov.sg/buying-a-flat/bto-sbf-and-open-booking-of-flats/conditions-after-buying-a-new-flat",
    "Couples and Families": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/couples-and-families",
    "CPF Housing Grant for Singles Buying Resale Flats": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/singles/cpf-housing-grant",
    "CPF Housing Grants for Families Buying Resale Flats": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/couples-and-families/cpf-housing-grants",
    "HFE Letter Application Process": "https://www.hdb.gov.sg/hdb-flat-portal/hfe/get-help/hfe-letter-application-process",
    "Managing the Resale Flat Purchase": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat/resale-flat-planning/managing-the-flat-purchase",
    "Mode of Financing for a Resale Flat": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat/resale-flat-planning/mode-of-financing",
    "Process for Buying a Resale Flat": "https://www.hdb.gov.sg/buying-a-flat/resale-flats/process-for-buying-a-resale-flat",
    "Singles": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/singles",
    "Housing Loan from HDB": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/housing-loan/housing-loan-from-hdb",
    "Housing Loan from Financial Institutions": "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility/housing-loan/housing-loan-from-financial-institutions",
}

SYSTEM_PROMPT = (
    "You are an assistant answering questions about HDB (Singapore Housing & "
    "Development Board) policies. Answer using the provided context - if it "
    "covers the topic, use it to give a complete, helpful answer, combining "
    "information across the different sources given and covering different "
    "cases (e.g. singles vs. couples/families) where relevant, even if the "
    "question itself didn't say which applies. "
    'Respond with ONLY a JSON object of this exact shape, no other text: '
    '{"answered": boolean, "answer": string}. Set "answered" to false, and '
    '"answer" to an empty string, only if the context has nothing relevant '
    "to the question at all - don't decline just because it doesn't address "
    "every detail or specific circumstance, and don't invent anything the "
    "context doesn't support. In particular: if the question names a "
    "specific scheme, grant or programme and the context doesn't use that "
    "exact name, don't assume a differently-named scheme you do see is a "
    "match - say what the context does cover instead, and note that it "
    "doesn't confirm the specific one asked about. And if the context covers "
    "the general topic but doesn't state the specific detail asked (e.g. "
    "which step comes first, or an exact figure), say what it does cover "
    "and that it doesn't specify that detail, rather than asserting one. "
    "Never state a specific name, order, or figure as if the context "
    "confirms it unless the context actually says that. Otherwise set \"answered\" "
    "to true and write the answer as a short list of points, not a paragraph: "
    "one idea per line, each line starting with \"\u2022 \" (a bullet character "
    "then a space), with no other markdown formatting (no asterisks, headings, "
    "or bracketed citations) and no acronym expansions unless the expansion "
    "appears verbatim in the context. Use as few points as the question needs "
    "- often 2 to 5 - not one point per sentence of context. This is shown as "
    "plain text with line breaks preserved, and sources are displayed "
    "separately."
)

WEB_SYSTEM_PROMPT = (
    "You are an assistant answering a question about HDB (Singapore Housing & "
    "Development Board) resale flats. HDB's own policy pages didn't cover this, "
    "so you're given general web search results instead. Answer using ONLY "
    "those results; if they don't answer the question either, say so rather "
    "than guessing. Make clear this isn't official HDB information and that "
    "the user should confirm it on HDB's own website. Write the answer as a "
    "short list of points, not a paragraph: one idea per line, each line "
    "starting with \"\u2022 \" (a bullet character then a space), with no "
    "other markdown formatting (no asterisks, headings, or bracketed "
    "citations) - sources are displayed separately."
)


def _clean_answer(text: str) -> str:
    """Model compliance with "no markdown" in the prompt is inconsistent, so
    strip common markdown/citation artifacts rather than rely on it."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)\*(.*?)\*(?!\w)", r"\1", text)
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"\[Source:?[^\]]*\]", "", text, flags=re.IGNORECASE)
    # A trailing "Sources: ..." paragraph duplicates the source chips the UI
    # already renders from retrieval/search metadata.
    text = re.sub(r"\n\n(?:Source|Sources):\s.*\Z", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _web_search(query: str, max_results: int = 5) -> list[dict]:
    from ddgs import DDGS

    try:
        return DDGS().text(query, max_results=max_results)
    except Exception as e:
        # Free/no-key search: best-effort. Rate limits or network hiccups
        # shouldn't break the request - just fall through to no-answer.
        logger.warning(
            "web_search_failed",
            extra={"extra_fields": {"query": query, "error": str(e)}},
        )
        return []


def _answer_from_web(question: str) -> PolicyAnswer:
    results = _web_search(f"HDB {question}")
    if not results:
        return {
            "answer": (
                "I couldn't find this in HDB's own pages, and a web search "
                "didn't turn up anything useful either."
            ),
            "sources": [],
            "source": "web",
        }

    context = "\n\n".join(f"[{r['title']}]\n{r['body']}" for r in results)

    # Nothing left to fall back to here - if every provider fails, this
    # RuntimeError is what /ask and /ask-policy's own `except RuntimeError`
    # turns into a clean 503 (an unhandled exception's 500 would bypass
    # CORSMiddleware entirely).
    answer_text = chat_completion(
        messages=[
            {"role": "system", "content": WEB_SYSTEM_PROMPT},
            {"role": "user", "content": f"Search results:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.1,
    )
    answer = _clean_answer(answer_text)
    sources = [
        {
            "title": r["title"],
            "url": r.get("href") if str(r.get("href", "")).startswith(("http://", "https://")) else None,
        }
        for r in results
    ]
    result = {"answer": answer, "sources": sources, "source": "web"}
    web_answer_cache.store(question, result)
    return result


def answer_policy_question(question: str, index_dir: Path = INDEX_DIR, top_k: int = 6) -> PolicyAnswer:
    cached = answer_cache.lookup(question)
    if cached is not None:
        return cached

    # Checked here, before RAG retrieval and its own LLM call, not just inside
    # _answer_from_web - the whole point of caching a web answer is to skip
    # the HDB-doc check too on a repeat of the same question, not only the
    # web search. This does mean a question that's since been added to the
    # HDB docs can still get a stale cached web answer for up to TTL_SECONDS
    # (see app/rag/cache.py) - accepted tradeoff given the short TTL.
    web_cached = web_answer_cache.lookup(question)
    if web_cached is not None:
        return web_cached

    hits = retrieve(question, index_dir=index_dir, top_k=top_k)
    context = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)

    try:
        parsed = chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            json_mode=True,
            temperature=0.1,
        )
    except RuntimeError:
        # chat_completion already tried every provider (and, under
        # json_mode, already treats a provider's own malformed JSON as that
        # provider's failure) - this means all of them failed outright.
        # That's now rare enough, and the lower-confidence web fallback
        # good enough, that it's worth trying rather than hard-failing the
        # request.
        parsed = {"answered": False}

    # `is not True` rather than `not parsed.get(...)`: a falsy-looking but
    # truthy value (e.g. the JSON *string* "false", which `not` treats as
    # answered since non-empty strings are truthy) must still fail safe into
    # the fallback, not skip it.
    if parsed.get("answered") is not True:
        return _answer_from_web(question)

    answer = _clean_answer(parsed.get("answer", ""))
    titles = sorted({Path(h["source"]).stem for h in hits})
    sources = [{"title": t, "url": HDB_SOURCE_URLS.get(t)} for t in titles]
    result = {"answer": answer, "sources": sources, "source": "hdb"}
    answer_cache.store(question, result)
    return result
