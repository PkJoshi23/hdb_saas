# Implementation Plan: Interactive Map & Amenity Pins

Source spec: none - scope was settled across several turns of conversation (see Overview).

## Overview

Show the predicted flat's location on a map, with labeled pins for the nearest MRT
station, mall, and school, each showing a straight-line distance. Most of the data side
already exists - `accessibility.py` already finds these nearest amenities for its blended
accessibility score, it just discards the identity/distance after using it. The real new
work is: (1) stop discarding that data, (2) fix a cache format that's missing amenity
names entirely, and (3) a genuinely new frontend map UI. Walking-route distance (via
OneMap's separate routing API) is **explicitly out of core scope** - a clearly-separated
optional Phase 5, not required to call this feature done.

## Architecture Decisions

- **Leaflet, not MapLibre.** Confirmed via search (not assumed) that OneMap serves plain
  256px raster XYZ tiles, not a vector tileset - a community snippet defines it as a
  raster source, and a 2026 OneMap-Orthophoto MapLibre project explicitly notes "OneMap
  natively serves 256px tiles" (blurry on retina because they're raster, stretched).
  MapLibre's main strength (vector/WebGL rendering) has nothing to render here; Leaflet is
  the simpler, lighter, purpose-built tool for consuming raster XYZ tiles, and needs no
  separate tile-hosting signup (Maptiler/Stadia) the way a MapLibre vector style usually
  would - consistent with this project's whole free/no-signup/OneMap-centric posture.
- **Exact tile URL/attribution/auth requirement is NOT assumed - it's Phase 1's first
  task.** Search turned up a 2015 ArcGIS-style endpoint and a separate `v3` XYZ-style
  pattern on `maps-a.onemap.sg`; both may be stale. Confirmed against onemap.gov.sg/apidocs
  directly, with a tiny standalone test page, before any production code depends on it.
- **next/dynamic(..., { ssr: false }) for the map component.** Leaflet touches `window`/DOM
  directly at import time and will crash Next.js App Router's server render otherwise - a
  known, real failure mode for Leaflet in Next.js, not a hypothetical.
- **A new `_nearest_amenity()` sibling function, not a replacement for
  `_nearest_amenity_m()`.** `overall_accessibility_score()` still needs the plain-float
  version for its blended score; this feature needs the full record (name, lat, lon,
  distance) for mall/school/hawker. Both reuse the same cached coordinate arrays - no
  duplicate fetching.
- **Cache format change: `app/data/cache/{mall,school,hawker}.json` go from bare `[lat,
  lon]` pairs to `[{name, lat, lon}, ...]`.** The names were always available from the
  source data (`singapore_malls_2026.csv`'s `Mall_Name`, data.gov.sg's `school_name`,
  OneMap's theme `NAME`) and are already being fetched - `_build_*_coords()` just never
  kept them. Fixing this means a one-time cache rebuild (delete the 3 existing files, run
  the builders again with the new shape), not a new data source.
- **MRT pins reuse `onemap.nearby_mrt_stops()` as-is - no gap there.** It already returns
  `name` per station; only the "pick the single nearest one" logic is new.
- **API shape: a new `nearby_amenities` field** (`{mrt: {...}, mall: {...}, school:
  {...}}`, each `{name, lat, lon, distance_m} | null`) added to `finalize()`'s result dict
  and `PricePredictResponse`, the same pattern `price_drivers` already used - `/ask`'s
  response needs no code change for the same reason it didn't last time (it passes
  `finalize()`'s dict straight through).
- **Walking-route distance is Phase 5, optional, not part of "done."** It needs a new live
  OneMap call per amenity per request (real added latency, not free the way the
  nearest-neighbour lookup is), and a polyline decode step for the frontend. Deliberately
  deferred; this plan's "Complete" checkpoint doesn't depend on it.

## Task List

### Phase 1: De-risk the two real unknowns before writing any UI

- [ ] Task 1: Confirm OneMap's current basemap tile URL template, attribution text, and
  whether it needs the same bearer-token auth the rest of `onemap.py` uses or is a public,
  no-auth tile endpoint - check onemap.gov.sg/apidocs directly, then prove it with a tiny
  standalone HTML page (plain Leaflet via CDN, no build step) that actually renders tiles
  over Singapore.
- [ ] Task 2: Rewrite `_build_mall_coords()`/`_build_school_coords()`/`_build_hawker_coords()`
  in `accessibility.py` to keep each amenity's name alongside its lat/lon. Delete the 3
  existing `app/data/cache/*.json` files and let them rebuild once. Confirm: the rebuilt
  files contain non-empty `name` for every entry, and the same entry count as before (so
  nothing silently got dropped in the rewrite).

### Checkpoint: Tile source confirmed, caches rebuilt with names
- [ ] Task 1's test page renders real map tiles over Singapore, with the confirmed URL
  template and attribution noted for Phase 4.
- [ ] Task 2's 3 cache files all carry names now; entry counts match their pre-rewrite
  values.

### Phase 2: Backend - return the nearest *named* amenity, not just a distance

- [ ] Task 3: Add `_nearest_amenity(name, lat, lon) -> dict | None` to `accessibility.py` -
  reuses `_cached_coords()`'s arrays (now carrying names after Task 2) and an argmin over
  the same Haversine distances `_nearest_distance_m()` already computes, returning
  `{"name", "lat", "lon", "distance_m"}` for the single closest mall/school/hawker, or
  `None` if the cache is empty/unreachable. Leaves `_nearest_amenity_m()` and
  `overall_accessibility_score()` untouched.
- [ ] Task 4: Add a similar "nearest of these" helper for MRT, reusing
  `onemap.nearby_mrt_stops()`'s existing live per-point result (already fetched in
  `predictor.py`'s `finalize()` for the bus/MRT counts) rather than a new OneMap call.
- [ ] Task 5: Wire into `predictor.py`'s `finalize()` - build `nearby_amenities` (`mrt`,
  `mall`, `school`) alongside the existing `counts`/`accessibility_score` computation
  (`predictor.py:306-310`), add it to the returned result dict.

### Checkpoint: Backend returns real named nearest amenities
- [ ] Manual check on 2-3 real postal codes (reuse the ones from the SHAP feature's
  checkpoint): `nearby_amenities` names are real, recognizable Singapore places: cross-check
  one result's distance by hand (e.g. against Google Maps) to sanity-check the number, not
  just that a number exists.

### Phase 3: Expose through the API

- [ ] Task 6: Add `nearby_amenities` (small `Amenity` Pydantic model, `name: str`,
  `lat: float`, `lon: float`, `distance_m: float`) to `PricePredictResponse` in `main.py`.
  Confirm `/ask`'s response needs no change (manual check, same reasoning as
  `price_drivers`).

### Checkpoint: API surfaces it correctly
- [ ] `POST /predict-price` and `POST /ask`->`/ask/resume` (via curl against the real
  running backend, same approach used for `price_drivers`) both return `nearby_amenities`
  with real names and distances.

### Phase 4: Frontend map rendering

- [ ] Task 7: Add `leaflet` + `react-leaflet` (+ `@types/leaflet`) to `frontend/package.json`,
  import Leaflet's CSS once.
- [ ] Task 8: Build a `FlatMap` component using Task 1's confirmed tile URL/attribution -
  centered on the flat's own lat/long (already in the price result), one pin for the flat
  itself and one each for `nearby_amenities.mrt`/`.mall`/`.school`, each with a popup/label
  showing name + distance. Wrapped in `next/dynamic(() => import(...), { ssr: false })`.
- [ ] Task 9: Add `nearby_amenities` to the `PriceResult` type in `frontend/src/lib/api.ts`
  (same pattern as `price_drivers`), wire `FlatMap` into `ResultView` (`Chat.tsx:699`),
  rendered near the existing `PriceDrivers` explanation.

### Checkpoint: Complete (core feature)
- [ ] End-to-end in the browser: map renders with 4 labeled pins (flat + 3 amenities) and
  correct distances, verified against a real backend payload (the browser pane can't reach
  `localhost:8010` directly - verify via a mocked-fetch real payload, the same workaround
  used for the SHAP feature, or a real end-to-end check if network access allows it by then).
- [ ] No regression to the rest of `ResultView` (price, verdict, warnings, `PriceDrivers`
  explanation all still render as before).
- [ ] No new Python dependency; the only new JS dependencies are `leaflet`/`react-leaflet`.

### Phase 5 (OPTIONAL - not required for "done"): Walking-route distance

- [ ] Task 10: Add `onemap.walking_route(lat1, lon1, lat2, lon2)` per OneMap's
  `/api/public/routingsvc/route` (`routeType=walk`), called concurrently (same
  `ThreadPoolExecutor` pattern `predictor.py` already uses) for the 2-3 shown amenities,
  replacing the straight-line `distance_m` with a real walking distance + duration, and
  decoding `route_geometry`'s polyline to draw the actual path on the map instead of a
  straight line between pins. Only start this after Phase 4 ships and only if the straight-
  line version turns out not to be good enough.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| OneMap's current tile URL/auth requirement turns out different from every example found (all were 2015-2022, possibly stale) | High - the whole map depends on this | Task 1 is a standalone spike against the live docs and a real test page, before any production code is written |
| Rebuilding the mall/school/hawker caches re-does ~170+ geocoding calls against OneMap/data.gov.sg - could be slow or hit a rate limit | Medium | One deliberate manual run (Task 2), not something that happens automatically on every deploy; the existing `_cached_coords()` pattern already tolerates a slow/failed build by falling back to `MAX_RADIUS_M` |
| Leaflet crashes on Next.js App Router's server render | Medium-High if missed | `next/dynamic(..., { ssr: false })` - a known, standard fix for this exact problem, built into Task 8 from the start rather than discovered via a crash |
| Nearest-by-straight-line amenity isn't always the nearest-by-actual-walking-route one (a highway/river between two points) | Low-Medium, accepted | Known limitation of core scope; Phase 5 (optional) is the only way to close this gap, and it's deliberately deferred |

## Open Questions

- Exact current OneMap tile URL template and its attribution text - resolved by Task 1,
  not before.
- Whether bus stops should also get a pin (goal as stated only mentioned MRT, mall,
  school) - deferred; easy to add later since `onemap.nearby_bus_stops()` already has
  everything `nearby_mrt_stops()` does.
