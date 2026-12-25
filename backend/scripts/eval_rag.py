"""Evaluation harness for the HDB RAG pipeline (app/rag/retrieval.py, app/rag/answering.py).

Measures what the pipeline audit found nothing measures today:
- Retrieval quality: recall@k and MRR of retrieve() against a hand-labeled
  question set (app/data/eval/rag_eval_questions.json), each question tagged
  with which source doc(s) should come back.
- Faithfulness: whether answer_policy_question()'s generated answer is
  actually grounded in the retrieved context, judged independently of the
  pipeline's own "answered" self-report (see run_faithfulness.py / Phase 3).

Usage (from backend/):
    .venv\\Scripts\\python.exe scripts\\eval_rag.py                  # full run
    .venv\\Scripts\\python.exe scripts\\eval_rag.py --retrieval-only  # no LLM calls, free, deterministic
    .venv\\Scripts\\python.exe scripts\\eval_rag.py --top-k 10

Cost note: a full (non---retrieval-only) run calls answer_policy_question()
once per question that needs a faithfulness verdict - same cost as a real
/ask-policy request, and it runs every time (no caching across eval runs;
see the cache-isolation note in run()). Don't loop this unattended.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from app.rag import retrieval  # noqa: E402

DATASET_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "eval" / "rag_eval_questions.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "app" / "data" / "eval" / "results"
BASELINE_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "eval" / "baseline.json"

# Floating-point noise between runs (library versions, platform differences)
# shouldn't fail the check - only a real quality drop should. 0.02 is loose
# enough to absorb that noise but tight enough that an actual regression
# (e.g. a doc silently dropped from the index, or stale vectors reused
# incorrectly) still trips it.
REGRESSION_TOLERANCE = 0.02


def load_baseline(path: Path = BASELINE_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_baseline(aggregate: dict, path: Path = BASELINE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    baseline = {"top_k": aggregate["top_k"], "recall_at_k": aggregate["recall_at_k"], "mrr": aggregate["mrr"]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)


def compare_to_baseline(aggregate: dict, baseline: dict) -> list[str]:
    """Returns a list of human-readable failure messages (empty = pass)."""
    failures = []
    if aggregate["top_k"] != baseline["top_k"]:
        failures.append(
            f"top_k mismatch: baseline was computed at top_k={baseline['top_k']}, "
            f"this run used top_k={aggregate['top_k']} - not a fair comparison, "
            f"rerun with --top-k {baseline['top_k']} or regenerate the baseline."
        )
        return failures  # no point comparing numbers from different top_k

    if aggregate["recall_at_k"] < baseline["recall_at_k"] - REGRESSION_TOLERANCE:
        failures.append(
            f"recall@{aggregate['top_k']} dropped: {aggregate['recall_at_k']:.3f} "
            f"vs baseline {baseline['recall_at_k']:.3f}"
        )
    if (aggregate["mrr"] is not None and baseline["mrr"] is not None
            and aggregate["mrr"] < baseline["mrr"] - REGRESSION_TOLERANCE):
        failures.append(f"MRR dropped: {aggregate['mrr']:.3f} vs baseline {baseline['mrr']:.3f}")
    return failures


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_at_k(retrieved_sources: list[str], expected_sources: set[str], k: int) -> bool:
    """True if at least one expected source appears in the top-k retrieved
    chunks' sources, or - for an unanswerable question (expected_sources is
    empty) - true if retrieval returned no sources at all. An unanswerable
    question with nonzero expected_sources would be a contradiction in the
    dataset itself, not something this function should silently accept, so
    the empty-expectation case is the only one where "nothing retrieved"
    counts as a hit."""
    top_sources = set(retrieved_sources[:k])
    if not expected_sources:
        return len(top_sources) == 0
    return bool(top_sources & expected_sources)


def reciprocal_rank(retrieved_sources: list[str], expected_sources: set[str]) -> float:
    """1/rank of the first retrieved chunk whose source is in expected_sources,
    0.0 if none appears anywhere in the ranked list. Undefined (returns None)
    for unanswerable questions - MRR is a ranking-quality metric and doesn't
    mean anything when there's nothing to rank towards."""
    if not expected_sources:
        return None
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in expected_sources:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(dataset: list[dict], top_k: int) -> dict:
    """Runs retrieve() once per question at a wide-enough top_k to compute
    both recall@top_k and a true MRR (which needs the full ranking, not just
    the top_k slice) - retrieve() itself already ranks every chunk in the
    corpus internally (see retrieval.retrieve), so asking for more hits back
    costs nothing extra once that ranking exists."""
    per_question = []
    for q in dataset:
        expected = set(q["expected_sources"])
        hits = retrieval.retrieve(q["question"], top_k=max(top_k, 50))
        retrieved_sources = [Path(h["source"]).stem for h in hits]

        hit = recall_at_k(retrieved_sources, expected, top_k)
        rr = reciprocal_rank(retrieved_sources, expected)
        per_question.append(
            {
                "id": q["id"],
                "question": q["question"],
                "expected_sources": sorted(expected),
                "retrieved_top_k_sources": retrieved_sources[:top_k],
                "recall_hit": hit,
                "reciprocal_rank": rr,
            }
        )

    scored = [r["reciprocal_rank"] for r in per_question if r["reciprocal_rank"] is not None]
    aggregate = {
        "top_k": top_k,
        "n_questions": len(per_question),
        "recall_at_k": sum(1 for r in per_question if r["recall_hit"]) / len(per_question),
        "mrr": (sum(scored) / len(scored)) if scored else None,
        "n_scored_for_mrr": len(scored),
    }
    return {"aggregate": aggregate, "per_question": per_question}


def print_retrieval_summary(result: dict) -> None:
    agg = result["aggregate"]
    print(f"\n=== Retrieval metrics (top_k={agg['top_k']}, n={agg['n_questions']}) ===")
    print(f"recall@{agg['top_k']}: {agg['recall_at_k']:.3f}")
    if agg["mrr"] is not None:
        print(f"MRR (over {agg['n_scored_for_mrr']} answerable questions): {agg['mrr']:.3f}")
    else:
        print("MRR: n/a (no answerable questions in dataset)")

    misses = [r for r in result["per_question"] if not r["recall_hit"]]
    if misses:
        print(f"\n{len(misses)} miss(es):")
        for r in misses:
            print(f"  [{r['id']}] expected {r['expected_sources']}, got {r['retrieved_top_k_sources']}")
    else:
        print("\nNo misses.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top-k", type=int, default=6, help="top_k passed to retrieve() (default: 6, matching the pipeline's own default)")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the faithfulness check (no LLM calls, deterministic, free)")
    parser.add_argument("--check-regression", action="store_true", help="compare retrieval metrics against app/data/eval/baseline.json; exit 1 on a drop")
    parser.add_argument("--update-baseline", action="store_true", help="with --check-regression: write this run's metrics as the new baseline instead of comparing")
    args = parser.parse_args()

    dataset = load_dataset()
    retrieval_result = evaluate_retrieval(dataset, top_k=args.top_k)
    print_retrieval_summary(retrieval_result)

    if args.check_regression:
        if args.update_baseline:
            write_baseline(retrieval_result["aggregate"])
            print(f"\nBaseline updated: {BASELINE_PATH}")
        else:
            baseline = load_baseline()
            failures = compare_to_baseline(retrieval_result["aggregate"], baseline)
            if failures:
                print("\nREGRESSION CHECK FAILED:")
                for f in failures:
                    print(f"  - {f}")
                sys.exit(1)
            print("\nRegression check passed - no drop vs baseline.")
        return

    report = {"retrieval": retrieval_result}

    if args.retrieval_only:
        print("\n(--retrieval-only: skipping faithfulness check)")
    else:
        from scripts import eval_faithfulness  # noqa: E402 (Phase 3)

        faithfulness_result = eval_faithfulness.evaluate_faithfulness(dataset)
        eval_faithfulness.print_faithfulness_summary(faithfulness_result)
        report["faithfulness"] = faithfulness_result

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
