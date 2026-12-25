# Todo: Interactive Map & Amenity Pins

Source plan: tasks/plan.md | Source spec: none (scoped in conversation)

## Phase 1: De-risk tile source + cache rebuild (spike)

- [x] Task 1: Confirm OneMap's current basemap tile URL, attribution, and auth requirement against onemap.gov.sg/apidocs. Prove it with a standalone HTML+Leaflet-via-CDN test page that actually renders tiles over Singapore.
  - Confirmed via onemap.gov.sg/docs/maps/ (live network requests + TileJSON): `https://www.onemap.gov.sg/maps/tiles/Default_HD/{z}/{x}/{y}.png`, no auth/token needed, EPSG:3857, zoom 11-19, bounds covering Singapore. Required attribution HTML captured verbatim from the docs page. Test page rendered real tiles (screenshot confirmed, correct Outram/Chinatown area for the test coordinates).
- [x] Task 2: Rewrite `_build_mall_coords()`/`_build_school_coords()`/`_build_hawker_coords()` in `accessibility.py` to keep each entry's name. Delete the 3 existing cache files, let them rebuild. Confirm every entry has a non-empty name and counts match the pre-rewrite files.
  - Done. Also added shared `_closest()`/`nearest_amenity()`/`nearest_of()` helpers while in there (needed by Task 3-4 anyway). Rebuilt caches: mall 170=170, hawker 129=129, school 337=337 (all match pre-rewrite counts), 0 blank names across all three.

### Checkpoint: Tile source confirmed, caches rebuilt with names
- [x] Test page renders real tiles with the confirmed URL/attribution.
- [x] All 3 cache files carry names; entry counts unchanged from before.

## Phase 2: Backend - nearest *named* amenity

- [x] Task 3: Add `_nearest_amenity(name, lat, lon) -> dict | None` to `accessibility.py` - `{name, lat, lon, distance_m}` for the closest mall/school/hawker, via argmin over the existing Haversine distances. Leaves `_nearest_amenity_m()`/`overall_accessibility_score()` untouched.
  - Added as public `nearest_amenity()` (not underscore-prefixed - predictor.py already calls `accessibility.overall_accessibility_score()`/`accessibility.MAX_RADIUS_M` as public names, so kept that convention for cross-module calls). Built on a shared private `_closest()` helper.
- [x] Task 4: Add a "nearest of these" helper for MRT, reusing the `nearby_mrt_stops()` result `predictor.py` already fetches - no new OneMap call.
  - Added as public `nearest_of(records, lat, lon)` - generic, takes any already-fetched `{name,lat,lon}` list. `predictor.py` will call it on the `mrt_stops` list `_fetch_live_data()` already returns.
- [x] Task 5: Wire into `finalize()` - add `nearby_amenities` (mrt/mall/school) to the result dict.

### Checkpoint: Backend returns real named nearest amenities
- [x] Manual check on 2-3 real postal codes: names are real Singapore places; one distance cross-checked by hand (e.g. Google Maps).
  - Checked via direct `finalize()` call (bypassing the API layer, since main.py's response model doesn't expose the field yet - that's Task 6): postal 560123 (Ang Mo Kio) -> AMK MRT Station 535m, Broadway Plaza 206m, AMK Secondary School 457m. Postal 520201 (Tampines) -> Tampines East MRT 381m, Tampines 1 mall 958m, Chongzheng Primary 358m. All real, recognizable places with plausible distances for those estates.

## Phase 3: Expose through the API

- [x] Task 6: Add `nearby_amenities` (`Amenity` Pydantic model) to `PricePredictResponse` in `main.py`. Confirm `/ask` needs no change.
  - Confirmed `/ask`/`/ask/resume` have no `response_model` (grepped main.py) - pass the dict straight through, as expected.

### Checkpoint: API surfaces it correctly
- [x] `POST /predict-price` and `POST /ask`->`/ask/resume` (curl against the real backend) both return `nearby_amenities` with real names/distances.
  - Both verified directly against the running dev server (`--reload`, so it picked up the changes live).

## Phase 4: Frontend map rendering

- [x] Task 7: Add `leaflet` + `react-leaflet` (+ `@types/leaflet`) to `frontend/package.json`; import Leaflet's CSS.
  - Installed react-leaflet 5.0.0 (peer-matches React 19.3.1 exactly) + leaflet 1.9.4. Checked react-leaflet's own `.d.ts` files for the current component API before writing code, per source-driven-development practice.
- [x] Task 8: Build `FlatMap` (Task 1's tile URL) - pin for the flat + one each for mrt/mall/school with name+distance labels. `next/dynamic(..., { ssr: false })`.
  - `frontend/src/components/FlatMap.tsx`. Used custom `L.divIcon` emoji pins instead of Leaflet's default marker icons - confirmed in Leaflet's own source that its default-icon path auto-detection doesn't work reliably under modern bundlers (a real, verified gotcha, not just the Next-SSR one already known going in).
- [x] Task 9: Add `nearby_amenities` to `PriceResult` in `api.ts`; wire `FlatMap` into `ResultView` near `PriceDrivers`.
  - Also added `latitude`/`longitude` to `PriceResult` (needed to center the map - hadn't been exposed to the frontend before).

### Checkpoint: Complete (core feature)
- [x] Map renders with 4 labeled pins and correct distances, verified against a real backend payload.
  - Verified end-to-end in the browser: real `/ask`->`/ask/resume` payload (postal 560123) via mocked `window.fetch` (backend reachable by curl, but blocked for the browser by a pre-existing `.env` `ALLOWED_ORIGIN_REGEX` locked to the production Vercel domain only - not something this feature touched; flagged to the user separately). Map rendered with all 4 pins (flat/MRT/mall/school) in the right place, correct OneMap attribution, and a popup ("ANG MO KIO SECONDARY SCHOOL · 457 m") confirmed on click.
- [x] No regression to the rest of `ResultView`.
  - Price, likely range, and the price-explanation paragraph all rendered correctly above the map in the same test.
- [x] No new Python dependency; only new JS deps are `leaflet`/`react-leaflet`.

## Phase 5 (OPTIONAL - not required for "done"): Walking-route distance

User decided to try it, with the understanding we roll it back if it doesn't work out.

- [x] Task 10a: Confirm the routing API's exact shape against OneMap's own official docs (not third-party sources - the ones found during the design discussion were explicitly unverified). Confirmed via onemap.gov.sg/apidocs/routing: `GET /api/public/routingsvc/route`, params `start`/`end` ("lat,lon" strings), `routeType=walk` (no `date`/`time`/`mode` needed - those are `pt`-only, despite the docs' single combined parameter table marking them all "REQUIRED"). Response: `route_summary.total_distance` (metres) / `total_time` (seconds), `route_geometry` - confirmed to be a standard Google-encoded polyline (the docs link straight to Google's own polyline-decoding page, not a custom format).
- [x] Task 10b: Add `onemap.walking_route(lat1, lon1, lat2, lon2) -> dict | None` - same token/header pattern as the rest of `onemap.py`. Returns `None` on OneMap's own 404 (no route found), consistent with this codebase's existing "treat unreachable/empty as a graceful fallback" pattern elsewhere.
  - Spike-tested directly against the real API before wiring it in: Ang Mo Kio flat -> AMK MRT came back 756m / 545s - a real walking path, not just the haversine straight line.
- [x] Task 10c: Wire into `predictor.py`'s `finalize()` - `_fetch_walking_routes()` augments each of the 3 `nearby_amenities` concurrently (same `ThreadPoolExecutor` pattern as `_fetch_live_data`), replacing the straight-line `distance_m` with the real walking distance and adding `duration_s`/`route_geometry`. Falls back to the straight-line amenity unchanged if OneMap can't route to it.
- [x] Task 10d: Add `duration_s`/`route_geometry` (both optional) to `main.py`'s `Amenity` model.

### Checkpoint: Backend walking-route data verified
- [x] Verified via `/predict-price` against the real running backend (postal 560123): all 3 amenities now carry real walking `distance_m`/`duration_s`/`route_geometry`, distances plausibly higher than the earlier straight-line numbers (MRT 535m->756m, mall 206m->316m, school 457m->716m).

- [x] Task 10e: Frontend - decode `route_geometry`'s polyline and draw the real path on `FlatMap`; update distance/popup labels to show walking time too.
  - Wrote a standalone polyline decoder (standard Google-encoded format, confirmed via OneMap's own docs linking to Google's own decoding reference rather than describing a format of their own) - no new npm dependency for this. Added `AmenityMarker` (marker + popup + its walking-path `Polyline`, one shared component for mrt/mall/school instead of 3 near-duplicate blocks).
- [x] Checkpoint: verified in the browser against real data, no regression to the core map.
  - Real backend payload (postal 560123, via mocked fetch for a deterministic run - LLM parsing is non-deterministic and this needed exact figures to check against). Mall pin popup: "Broadway Plaza · 316 m · 4 min walk" - matches the real API response exactly. Purple walking path renders correctly, following actual streets around Ang Mo Kio Park rather than a straight line. No console errors from the run itself.
