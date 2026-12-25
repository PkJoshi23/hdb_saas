"""Faithfulness half of the RAG eval harness (see eval_rag.py).

For each dataset question, runs the real answer_policy_question() pipeline
(cache-isolated - see _isolated_answer_cache below) and has an independent
LLM-judge call grade whether the resulting answer is actually grounded in
HDB's retrieved context, rather than trusting the pipeline's own
self-reported "answered" boolean. One answer_policy_question() call plus one
judge call per question - this costs real provider quota every run (see
eval_rag.py's module docstring).

Judging reuses the same chat_completion() fallback chain (Gemini -> Groq ->
DeepSeek) the pipeline itself answers with, rather than adding a second
provider just for judging - see spec/SPEC-rag-eval-harness.md's Open
Questions for why that's a real trade-off (a provider can be lenient
towards its own style of answer) rather than a settled decision.
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from app.llm.client import chat_completion
from app.rag import answering, retrieval
from app.rag.cache import answer_cache

VERDICTS = ("grounded", "partially_grounded", "ungrounded", "correctly_declined")

JUDGE_SYSTEM_PROMPT = f"""You are grading one answer from an HDB (Singapore Housing & Development
Board) policy Q&A pipeline, for an internal eval harness - not the end user.

You are given: the user's question, the context chunks the pipeline retrieved from HDB's own
policy docs, the pipeline's own self-reported "answered" flag (did it think the retrieved
context covered the question), and the final answer text it produced (which may instead come
from a web-search fallback when the pipeline itself decided the HDB context didn't cover the
question - this is shown to you as the "answer_source" field: "hdb" or "web").

Grade the answer into exactly one of these categories:
- "grounded": the answer is fully supported by the retrieved HDB context (or, for a web-fallback
  answer, honestly and clearly flags that it's not official HDB information).
- "partially_grounded": most of the answer is supported by the context, but it adds at least one
  claim the context doesn't actually state.
- "ungrounded": the answer makes claims the retrieved context doesn't support, stated as if they
  were - i.e. a hallucination - OR a web-fallback answer that fails to disclose it isn't official
  HDB information.
- "correctly_declined": the question genuinely isn't covered by HDB's retrieved context (e.g. it's
  off-topic for HDB policy, like a general Singapore or unrelated question), and the pipeline's
  answer correctly says so rather than inventing an answer.

Also independently decide, from the context and the question alone (ignore the pipeline's own
flag for this part): does the context have at least something relevant to the question - true
or false? This mirrors the pipeline's own documented rule for its "answered" flag (it is
deliberately lenient: it should stay true even when the context doesn't address every detail or
specific circumstance, such as a named sub-scheme or an exact step order, and only go false when
the context has nothing relevant to the question at all) - it is NOT asking whether the context
confirms every specific detail the question names. A context that's on-topic but doesn't pin
down one specific fact the question asked about, answered honestly with that gap disclosed, is
"grounded" above AND context_covers_question should be true - that combination is the system
working as intended, not a disagreement. This is compared against the pipeline's own "answered"
flag to catch the genuine mismatches: the pipeline claiming to answer from context that's
actually irrelevant, or declining when the context was in fact on-topic.

Respond with ONLY a JSON object of this exact shape, no other text:
{{"verdict": one of {list(VERDICTS)}, "context_covers_question": boolean, "rationale": string (one sentence)}}"""


@contextmanager
def _isolated_answer_cache():
    """Point answer_cache at a throwaway temp file for the duration of the
    block, so eval runs never read from or write to the real
    app/data/cache/answer_cache.json - a faithfulness run must not get a
    free pass by serving a previously-cached production answer instead of
    actually exercising generation, and must not pollute that cache with
    eval traffic either. Restores the real path and drops any in-memory
    state on exit so a later import elsewhere in the same process reloads
    the real cache instead of carrying this run's state forward."""
    real_path = answer_cache.path
    real_entries = answer_cache._entries
    with tempfile.TemporaryDirectory() as tmp_dir:
        answer_cache.path = Path(tmp_dir) / "answer_cache.json"
        answer_cache._entries = None
        try:
            yield
        finally:
            answer_cache.path = real_path
            answer_cache._entries = real_entries


def _judge(question: str, context: str, answered_flag: bool, answer_source: str, answer_text: str) -> dict:
    user_content = (
        f"Question: {question}\n\n"
        f"Retrieved HDB context:\n{context or '(none retrieved)'}\n\n"
        f"Pipeline's own \"answered\" flag: {answered_flag}\n"
        f"Answer source: {answer_source}\n\n"
        f"Final answer:\n{answer_text}"
    )
    try:
        parsed = chat_completion(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            json_mode=True,
            temperature=0,
        )
    except RuntimeError as e:
        return {"verdict": "judge_error", "context_covers_question": None, "rationale": str(e)}

    verdict = parsed.get("verdict")
    if verdict not in VERDICTS:
        return {
            "verdict": "judge_error",
            "context_covers_question": parsed.get("context_covers_question"),
            "rationale": f"judge returned an unrecognized verdict: {verdict!r}",
        }
    return parsed


def evaluate_faithfulness(dataset: list[dict], top_k: int = 6) -> dict:
    per_question = []
    with _isolated_answer_cache():
        for q in dataset:
            hits = retrieval.retrieve(q["question"], top_k=top_k)
            context = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)

            try:
                result = answering.answer_policy_question(q["question"], top_k=top_k)
                answer_source = result["source"]
                answer_text = result["answer"]
                pipeline_error = None
            except RuntimeError as e:
                answer_source, answer_text = None, None
                pipeline_error = str(e)

            if pipeline_error is not None:
                per_question.append(
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "pipeline_error": pipeline_error,
                        "verdict": "pipeline_error",
                    }
                )
                continue

            pipeline_answered = answer_source == "hdb"
            judged = _judge(q["question"], context, pipeline_answered, answer_source, answer_text)
            disagreement = (
                judged.get("context_covers_question") is not None
                and judged["context_covers_question"] != pipeline_answered
            )
            per_question.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "answer_source": answer_source,
                    "pipeline_answered_flag": pipeline_answered,
                    "judge_context_covers_question": judged.get("context_covers_question"),
                    "self_report_disagreement": disagreement,
                    "verdict": judged["verdict"],
                    "rationale": judged.get("rationale"),
                }
            )

    counts: dict[str, int] = {}
    for r in per_question:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    disagreements = [r for r in per_question if r.get("self_report_disagreement")]

    return {
        "aggregate": {
            "n_questions": len(per_question),
            "verdict_counts": counts,
            "n_self_report_disagreements": len(disagreements),
        },
        "per_question": per_question,
    }


def print_faithfulness_summary(result: dict) -> None:
    agg = result["aggregate"]
    print(f"\n=== Faithfulness metrics (n={agg['n_questions']}) ===")
    for verdict, count in sorted(agg["verdict_counts"].items()):
        print(f"  {verdict}: {count}")

    disagreements = [r for r in result["per_question"] if r.get("self_report_disagreement")]
    if disagreements:
        print(f"\n{len(disagreements)} self-report disagreement(s) (pipeline's \"answered\" flag vs. judge's independent read):")
        for r in disagreements:
            print(
                f"  [{r['id']}] pipeline_answered={r['pipeline_answered_flag']}, "
                f"judge_context_covers_question={r['judge_context_covers_question']}"
            )
    else:
        print("\nNo self-report disagreements.")
