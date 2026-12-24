# Todo: SHAP-Style Price Explanations

Source plan: tasks/plan.md | Source spec: none (scoped in conversation)

## Phase 1: De-risk pred_contrib (spike)

- [x] Task 1: Ran a throwaway script against the real `hdb_price_model.pkl` (postal code 050004, a real block), building the row the same way `finalize()` does. Confirmed: `model["model"]` is a plain `lightgbm.basic.Booster`; `.predict(X, pred_contrib=True)` returns shape `(1, 16)` = `(1, len(model["features"]) + 1)` exactly as expected; `exp(bias + sum(contribs))` reconstructed the same price as the normal `.predict(X)` call to within 1e-14 in log-space (effectively exact, not approximate). No surprises - proceeding with the plan as written, keeping the existing normal `.predict()` call untouched and adding a second `pred_contrib=True` call for the driver list, rather than deriving the main price from the contrib sum.

### Checkpoint: pred_contrib confirmed usable
- [x] Result unambiguous - proceeding to Phase 2.

## Phase 2: Driver list in Python (backend only)

- [x] Task 2: Added `EXPLAINABLE_FEATURES` (flat_type, flat_model, floor_area_sqm, storey_range, remaining_lease_years, town, the 4 bus/MRT counts, overall_accessibility_score - excluding hdb_lat/hdb_long/resale_month/resale_year) to `predictor.py`, each mapped to a label-formatting function.
- [x] Task 3: Added `_top_price_drivers(features, values, contrib_row, top_n=3)`. Unit-checked with hand-built fake data (a 5-feature row including hdb_lat and resale_month with deliberately huge contributions) - confirmed both excluded features never appear in the output despite dominating the raw contributions, and `top_n` is respected.
- [x] Task 4: Wired into `finalize()` - kept the existing normal `.predict()` call untouched (per Task 1's finding, no need to derive price from the contrib sum), added one `.predict(X, pred_contrib=True)` call on the same `row`/`X`, passed through `_top_price_drivers`, added `price_drivers` to the result dict.

### Checkpoint: Backend produces a sane driver list
- [x] Manual check on 3 real postal codes (Central Area/3-room/47yr lease, Bukit Merah/3-room, Clementi/4-room/90yr lease): labels and signs matched intuition in all three (shorter lease -> negative, smaller floor area -> negative, pricier town -> positive, long lease + bigger floor -> positive), no excluded feature appeared in any.
- [x] `price`, `price_low`, `price_high`, `verdict`, `warnings` unchanged - confirmed by inspection, nothing in their code path was touched, only a new field added.

## Phase 3: Expose through the API

- [x] Task 5: Added `PriceDriver` Pydantic model (`feature`, `label`, `approx_impact`) and `price_drivers: list[PriceDriver] = []` to `PricePredictResponse` in `main.py`. Confirmed `/ask`'s dict-based response needed no code change.

### Checkpoint: API surfaces it correctly
- [x] `POST /predict-price` (real running backend, postal code 050004) returns `price_drivers` with the expected shape, identical values to the standalone manual check.
- [x] `POST /ask` -> `/ask/resume` (same case, through the confirm-fields flow) returns the same `price_drivers`, unmodified, inside `price` - no `main.py` change was needed for this path.

## Phase 4: Frontend rendering

- [x] Task 6: Added `PriceDriver` type and `price_drivers?: PriceDriver[]` to `PriceResult` in `frontend/src/lib/api.ts`.
- [x] Task 7: Added a `PriceDrivers` component, rendered under the price/verdict/warnings block in `ResultView` (`Chat.tsx`). Went through two revisions: a bulleted +/- list read like debug output, then a plain "pushed up by / pulled down by" paragraph; final version matches the user's requested style directly - "Predicted at $517k. This is +$65k higher than typical due to the town (Central Area), offset by -$160k for the floor area (67 sqm) and the remaining lease (47 years) (approximate, not an exact breakdown)." Uses "than typical" rather than "than average for the town" since the baseline isn't actually computed per-town. Still plain string templating via `buildPriceExplanation()`, no LLM.

### Checkpoint: Complete
- [x] End-to-end: `/predict-price` and `/ask`->`/ask/resume` both confirmed via curl against the real running backend to return `price_drivers`. The frontend rendering was verified in the browser against that exact real response (the browser pane's sandbox can't reach `localhost:8010` directly, a tooling limitation - so the real backend call was done via curl, and the UI was verified by feeding it that real payload) - driver list rendered with correct labels, signs, and the "approximate" caveat.
- [x] Confirmed via `grep` - no `chat_completion` import/call in `predictor.py`. Price path stays LLM-free.
- [x] Confirmed via `git diff --stat` - no changes to `requirements*.txt` or `package.json`. No new dependency.
