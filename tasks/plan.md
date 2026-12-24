# Implementation Plan: SHAP-Style Price Explanations

Source spec: none — scope was settled directly with the user in conversation rather than
a written spec, since it was small enough to fully pin down there (see Overview).

## Overview

`predictor.py`'s `finalize()` already builds the model's 15-feature input row and calls
`model["model"].predict(...)` once to get a single price number
(`backend/app/ml/predictor.py:312-323`). This adds a second, essentially free call to the
same already-loaded LightGBM Booster with `pred_contrib=True`, which returns LightGBM's
native (exact Tree SHAP) per-feature contribution for that same row - no new dependency,
no `shap` package. The top few contributing features, converted to an approximate dollar
delta and given a human-readable label, are returned alongside `price_low`/`price_high`/
`verdict` and rendered as a plain list in the frontend - no LLM involved anywhere in this
path, same as today.

## Architecture Decisions

- **LightGBM's native `pred_contrib=True`**, not the `shap` package - the model is already
  a loaded `Booster` (or sklearn-wrapper; confirmed in Task 1), and both support this kwarg
  directly. Zero new dependencies, negligible extra compute (one more `.predict()` call on
  a row already built).
- **Dollar deltas are an approximation, computed and labeled as one.** The model predicts
  `log(price)` (`predictor.py:323`), so `pred_contrib`'s output is additive in log-space,
  not dollars. Each feature's approximate marginal dollar impact is computed as
  `exp(base_value + contrib_i) - exp(base_value)` against the contribution array's own
  bias/expected-value term - a standard linear-in-log-space approximation, not an exact
  decomposition that sums perfectly to the total price. This gets stated in the field name
  (`approx_impact`, not `impact`) and in the user-facing copy.
- **A fixed allow-list of "explainable" features**, not every column the model uses.
  `hdb_lat`, `hdb_long`, `resale_month`, and `resale_year` are real inputs
  (`predictor.py:314-318`) but meaningless or confusing to show a user as a "driver" of
  their price (raw coordinates; a calendar index). Only flat_type, flat_model,
  floor_area_sqm, storey_range, remaining_lease_years, town, the bus/MRT proximity counts,
  and overall_accessibility_score are eligible to appear as a driver, each with its own
  display label and value formatter (e.g. `storey_range` "16 TO 18" -> "a high floor
  (16-18)").
- **No LLM involved.** The price path has zero LLM calls today (`run_predict_price` in
  `graph.py` calls `predictor.finalize()` directly, no `chat_completion`). This stays that
  way: the driver list is computed deterministically in Python and rendered with a plain
  template in the frontend, not narrated by the LangGraph synthesizer. Keeps the numbers
  guaranteed-correct and adds no new provider-failure point or latency to a path that
  currently has none.
- **`/ask`'s price result needs no main.py change.** `graph.py`'s `run_predict_price`
  passes `predictor.finalize()`'s return dict straight through to
  `state["price_result"]` -> `response["price"]` (`graph.py:269-281`, `_to_response` at
  `graph.py:398`) with no reshaping. Only `/predict-price`'s `PricePredictResponse` Pydantic
  model (`main.py:146-161`) needs a new field added explicitly.

## Task List

### Phase 1: De-risk `pred_contrib` against the real model (spike, no production code change)

- [ ] Task 1: In a throwaway script (same pattern as `predict_price.py` at the repo root),
  load the real `hdb_price_model.pkl`, build one real feature row the way `finalize()`
  does, and call `model["model"].predict(np.array([row]), pred_contrib=True)`. Confirm:
  (a) it doesn't raise, (b) the returned array's shape is `(1, len(model["features"]) + 1)`,
  (c) summing one row's contributions plus the bias term and exponentiating roughly
  recovers the same price `finalize()` already returns for that row (sanity check the
  decomposition is coherent, not necessarily exact). Record the actual object type
  (`lightgbm.Booster` vs `LGBMRegressor`) and whether `pred_contrib` needed any different
  call shape than assumed above.

### Checkpoint: pred_contrib confirmed usable
- [ ] Task 1's result is unambiguous: shape and bias-term math check out (proceed to
  Phase 2), or they don't (stop and report back - e.g. if the model object turns out to be
  something `pred_contrib` isn't supported on, or the feature order doesn't line up with
  `model["features"]` the way `row` assumes).

### Phase 2: Compute driver list in Python (backend only, no API shape change yet)

- [ ] Task 2: Add a feature allow-list + label/value-formatter table in `predictor.py`
  (flat_type, flat_model, floor_area_sqm, storey_range, remaining_lease_years, town, the
  four bus/MRT count features, overall_accessibility_score - explicitly excluding hdb_lat,
  hdb_long, resale_month, resale_year even if they contribute).
- [ ] Task 3: Add a pure function (e.g. `_top_price_drivers(model, row, contrib_row) ->
  list[dict]`) that: filters contributions to the allow-list, converts each to an
  approximate dollar delta against the bias term, sorts by absolute dollar magnitude, and
  returns the top 3 as `{"feature": ..., "label": ..., "approx_impact": ...}` (positive or
  negative). Unit-testable with a hand-built fake `model`/`row`/`contrib_row` - no real
  model file needed for this test.
- [ ] Task 4: Wire it into `finalize()` - call `.predict(..., pred_contrib=True)` once on
  the same `row` already built, pass the result through Task 3's function, add the output
  to the returned dict as `price_drivers` (`predictor.py:326-337`).

### Checkpoint: Backend produces a sane driver list
- [ ] Manual check: call `predictor.predict(...)` (or `finalize()` directly) for 2-3 real
  postal codes/flat types already known to work, print `price_drivers`, and eyeball that
  the labels make sense, the signs match intuition (e.g. a higher floor shows positive,
  a shorter remaining lease shows negative), and no excluded feature (lat/long, resale
  month/year) ever appears.
- [ ] Existing behavior unchanged: `price`, `price_low`, `price_high`, `verdict`,
  `warnings` etc. are identical to before this change for the same inputs (this only adds
  a field, doesn't touch the existing ones).

### Phase 3: Expose through the API

- [ ] Task 5: Add `price_drivers: list[PriceDriver] = []` (a small new `PriceDriver`
  Pydantic model: `feature: str`, `label: str`, `approx_impact: float`) to
  `PricePredictResponse` in `main.py:146-161`. Confirm `/ask`'s response needs no change
  (per the Architecture Decision above) by checking its response still carries
  `price_drivers` through unmodified - it's a plain dict, not validated by a Pydantic
  response model, so this should need no code change, only a manual check.

### Checkpoint: API surfaces it correctly
- [ ] `POST /predict-price` response includes `price_drivers` with the expected shape
  (manual `curl`/HTTP check against the running dev backend).
- [ ] `POST /ask` (a price-needing question) response's `price` object also includes
  `price_drivers`, unmodified from what `finalize()` returned.

### Phase 4: Frontend rendering

- [ ] Task 6: Add `price_drivers?: { feature: string; label: string; approx_impact: number
  }[]` to the `PriceResult` type in `frontend/src/lib/api.ts`.
- [ ] Task 7: Render the drivers in `ResultView` (`frontend/src/components/Chat.tsx:699`),
  directly under the existing price/verdict/warnings block - a short plain-template line
  per driver (e.g. "+$35,000 - a high floor (16-18)" / "-$18,000 - 68 years remaining
  lease"), with a one-line "approximate, not exact" caveat shown once above the list, not
  per line. No markdown/LLM rendering needed here - plain JSX, same pattern as the
  existing warnings list.

### Checkpoint: Complete
- [ ] End-to-end: ask a real price question through the running frontend+backend, confirm
  the driver list renders under the price with sensible labels and a visible "approximate"
  caveat.
- [ ] No LLM call was added anywhere on the price path (confirm by grep: `predictor.py`
  still has no `chat_completion` import/call).
- [ ] No new Python or JS dependency was added (confirm `requirements*.txt` and
  `package.json` are unchanged).

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| `pred_contrib`'s shape or the model object type doesn't match what's assumed (raw Booster vs sklearn wrapper, or a feature-order mismatch with `model["features"]`) | High - the whole feature depends on this lining up | Phase 1 spike checks this against the real `.pkl` before any production code is written |
| The log-space-to-dollar approximation looks "wrong" for flats where multiple large contributions interact non-additively (the per-feature deltas won't sum exactly to the total price swing) | Medium - could read as a bug rather than an inherent approximation | Label the field `approx_impact`, not `impact`; show one explicit "approximate" caveat in the UI; don't claim or display that the deltas sum to the total |
| A technically-large contribution from an excluded feature (hdb_lat/hdb_long/resale_month/resale_year) quietly dominates the "real" signal, making the shown top-3 from the allow-list look smaller than they actually are relative to the true decomposition | Low-Medium | Known and accepted - these features are genuinely not meaningful to show a user; not something this feature needs to fix, just not misrepresent (no claim that the shown drivers are the only or largest ones) |

## Open Questions

- Exact object type of `model["model"]` and whether `pred_contrib=True` needs any
  different call shape than assumed (resolved by Task 1, not before).
- Whether 3 drivers is the right number to show, or 2/4 reads better in the actual UI -
  deferred to Phase 4 eyeballing, easy to tune after the fact (it's a slice, not a
  constant baked into the backend contract).
