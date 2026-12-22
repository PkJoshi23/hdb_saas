# Spec: Eval Regression Check — V1

## Objective

The audit's remaining action item was "wire the eval harness into a regression check (run on `pipeline.py`/doc changes)." Checking what's actually available to wire into: **this project has no `.git` directory at all** (confirmed: `git rev-parse --is-inside-work-tree` fails with "not a git repository") and no `.github/workflows` or any other CI config. So "wire into CI" isn't an available option today - there's no git history, no remote, no CI runner to hook into.

V1 delivers what's actually achievable given that: a `--check-regression` mode for `eval_rag.py` that runs the deterministic retrieval metrics (no LLM calls, no cost) and compares them against a committed baseline file, exiting non-zero with a clear message if quality has dropped. This becomes a manual gate a developer runs before/after touching `pipeline.py` or the docs in `app/data/hdb_docs/` - exactly the two things that can move retrieval quality. If this project is ever put under version control with CI, this same command is what a workflow step would call; that wiring itself is out of scope here since there's no CI to wire it into yet.

## Tech Stack

No new dependency - extends the existing `eval_rag.py` (stdlib `argparse`/`json` already used there).

## Commands

```
.venv\Scripts\python.exe scripts\eval_rag.py --check-regression
.venv\Scripts\python.exe scripts\eval_rag.py --check-regression --update-baseline
```

## Project Structure

```
backend/app/data/eval/baseline.json   -> NEW: committed baseline (recall_at_k, mrr, top_k)
                                           from the current, known-good index
backend/scripts/eval_rag.py           -> add --check-regression and --update-baseline
                                           flags; add compare_to_baseline()
```

## Code Style

```python
BASELINE_PATH = Path(__file__).resolve().parent.parent / "app" / "data" / "eval" / "baseline.json"

# Floating-point noise between runs (library versions, platform differences)
# shouldn't fail the check - only a real quality drop should. 0.02 is loose
# enough to absorb that noise but tight enough that an actual regression
# (e.g. the Phase-2 incremental-ingestion bug class: a doc silently dropped,
# or stale vectors reused incorrectly) still trips it.
REGRESSION_TOLERANCE = 0.02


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
```

`main()` gains:
```python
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
    return  # skip the normal results-file write and (if any) faithfulness run
```

## Testing Strategy

No pytest in this repo. Manual verification:
1. `--update-baseline` against the current real index; confirm `baseline.json` is written with the current recall@6/MRR (0.914/0.679, per the last several eval runs this session).
2. `--check-regression` immediately after, against the same index; confirm it passes with exit code 0.
3. Simulate a regression: patch `evaluate_retrieval` (or just hand-edit the baseline temporarily) to a higher recall value than reality, confirm `--check-regression` fails with exit code 1 and a clear message naming which metric dropped and by how much.
4. Confirm `--check-regression` with a different `--top-k` than the baseline's fails with the top_k-mismatch message, not a bogus numeric comparison.

## Boundaries

- **Always do:** `--check-regression` alone (no `--update-baseline`) must never modify `baseline.json` - only reads it.
- **Ask first:** nothing new here - no dependency, no CI config (none exists to add to).
- **Never do:** silently auto-update the baseline on a passing run - that would let a slow, repeated regression (each one just under the tolerance) ratchet the bar down over time with nobody deciding to. Updating the baseline is always an explicit `--update-baseline` call, treated as "I looked at this and the new numbers are the accepted normal," same as the user explicitly approving the grounding-fix changes earlier this session.

## Success Criteria

- `eval_rag.py --check-regression` runs the retrieval-only metrics (no LLM calls) and exits 0 when they're at or above baseline (within tolerance), exits 1 with a clear per-metric message otherwise.
- `eval_rag.py --check-regression --update-baseline` writes the current run's `recall_at_k`/`mrr`/`top_k` to `app/data/eval/baseline.json`, and only in that mode.
- A `top_k` mismatch between the current run and the stored baseline is reported as its own distinct failure, not silently compared as if equivalent.
- `app/data/eval/baseline.json` exists in the repo at the end of this task, reflecting the current (already-verified-correct) index's actual numbers.

## Out of Scope (Deferred)

- Actual CI wiring (a GitHub Actions workflow step, a pre-commit hook, etc.) - there's no `.git` directory, no CI runner, and no remote to wire into; this is a prerequisite gap, not a decision this spec is making. If/when this project goes under version control with CI, `eval_rag.py --check-regression` is the exact command such a step would call.
- Regression-checking the faithfulness metrics (grounded/ungrounded/etc.) - those need real LLM calls, aren't free or deterministic, and are exactly the kind of check this session already flagged shouldn't run unattended/automatically (see the faithfulness-harness spec's own cost caveat). Retrieval-only regression checking is the free, deterministic, automatable part; faithfulness stays a manual, deliberate run.
- Multiple historical baselines / trend tracking over time - one current baseline is enough for "did this change make things worse," which is the actual question this spec answers.

## Open Questions

None.
