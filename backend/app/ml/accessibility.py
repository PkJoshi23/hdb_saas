"""Live overall_accessibility_score for a point, replacing the model's precomputed
training-time value. Five amenity distances, each turned into a 0-100 score by
exponential distance decay, combined by a fixed weighted sum:

    0.35 * rail + 0.25 * bus + 0.10 * hawker + 0.10 * mall + 0.20 * school

Rail/bus distances reuse OneMap's own per-point Nearby Transport API (same one
predictor.py already calls for live bus/MRT counts) - a single point query, so
nothing to cache. Hawker/mall/school locations are instead a whole national list
fetched once (OneMap's Themes API, the local malls CSV geocoded via OneMap, and
data.gov.sg's school directory geocoded via OneMap) and cached to
app/data/cache/*.json, so inference only ever does a local nearest-neighbour search
over them instead of re-fetching the list on every prediction.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import requests

from app.ml import onemap

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
MALLS_CSV = Path(__file__).resolve().parents[3] / "singapore_malls_2026.csv"
SCHOOLS_API_URL = "https://data.gov.sg/api/action/datastore_search"
SCHOOLS_DATASET_ID = "d_688b934f82c1059ed0a6993d2a829089"  # data.gov.sg: General Information of Schools
HAWKER_THEME = "ssot_hawkercentres"  # OneMap's Themes API query name for NEA's hawker centres
MAX_RADIUS_M = 5000  # OneMap's own cap on the Nearby Transport API; also our "nothing nearby" fallback

# amenity key -> (weight, decay distance in metres)
_WEIGHTS = {"rail": (0.35, 800), "bus": (0.25, 300), "hawker": (0.10, 500), "mall": (0.10, 1000), "school": (0.20, 1000)}

_coord_cache: dict[str, np.ndarray] = {}


def _nearest_distance_m(lat: float, lon: float, coords: np.ndarray) -> float:
    """Haversine distance (metres) from (lat, lon) to the closest row of an (N, 2) lat/lon array."""
    earth_radius_m = 6_371_000.0
    lat1, lats2 = np.radians(lat), np.radians(coords[:, 0])
    dlat, dlon = lats2 - lat1, np.radians(coords[:, 1]) - np.radians(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lats2) * np.sin(dlon / 2) ** 2
    return float(2 * earth_radius_m * np.min(np.arcsin(np.sqrt(a))))


def _build_mall_coords() -> list[list[float]]:
    """Geocodes singapore_malls_2026.csv's addresses, each of which already carries its own postal code."""
    coords = []
    with open(MALLS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            match = re.search(r"\b(\d{6})\b", row.get("Address", ""))
            latlon = onemap.geocode_postal_code(match[1]) if match else None
            if latlon:
                coords.append(list(latlon))
    return coords


def _build_hawker_coords() -> list[list[float]]:
    return [[p["lat"], p["lon"]] for p in onemap.theme_locations(HAWKER_THEME)]


def _build_school_coords() -> list[list[float]]:
    coords, offset = [], 0
    while True:
        response = requests.get(
            SCHOOLS_API_URL,
            params={"resource_id": SCHOOLS_DATASET_ID, "limit": 100, "offset": offset},
            timeout=onemap.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        records = response.json()["result"]["records"]
        if not records:
            return coords
        for record in records:
            latlon = onemap.geocode_postal_code(str(record["postal_code"]).strip())
            if latlon:
                coords.append(list(latlon))
        offset += len(records)


_BUILDERS = {"mall": _build_mall_coords, "hawker": _build_hawker_coords, "school": _build_school_coords}


def _cached_coords(name: str) -> np.ndarray:
    """Coordinates for an amenity type, from app/data/cache/<name>.json - built from its source and
    saved there the first time, loaded straight from the cache file every time after."""
    if name in _coord_cache:
        return _coord_cache[name]
    cache_file = CACHE_DIR / f"{name}.json"
    if cache_file.exists():
        coords = np.array(json.loads(cache_file.read_text()), dtype=float)
    else:
        coords = np.array(_BUILDERS[name](), dtype=float)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(coords.tolist()))
    _coord_cache[name] = coords
    return coords


def _nearest_amenity_m(name: str, lat: float, lon: float) -> float:
    try:
        coords = _cached_coords(name)
    except (RuntimeError, requests.RequestException, OSError):
        return MAX_RADIUS_M  # OneMap/data.gov.sg unreachable - treat as "nothing nearby" rather than fail
    return _nearest_distance_m(lat, lon, coords) if len(coords) else MAX_RADIUS_M


def _nearest_transport_m(lat: float, lon: float, lookup) -> float:
    """Distance to the nearest stop/station OneMap returns within its own max radius, or that radius if none."""
    try:
        stops = lookup(lat, lon, radius_m=MAX_RADIUS_M)
    except (RuntimeError, requests.RequestException):
        return MAX_RADIUS_M
    if not stops:
        return MAX_RADIUS_M
    return _nearest_distance_m(lat, lon, np.array([[s["lat"], s["lon"]] for s in stops], dtype=float))


def overall_accessibility_score(
    hdb_lat: float, hdb_long: float, rail_m: float | None = None, bus_m: float | None = None
) -> float:
    """0-100: a weighted sum of exponential distance-decay scores (100 * exp(-distance_m / decay_m))
    to the nearest rail station, bus stop, hawker centre, mall and school.

    `rail_m`/`bus_m` let a caller that's already fetched OneMap's nearby stops for its own purposes
    (predictor.py's live bus/MRT counts, fetched at the same MAX_RADIUS_M) pass in the nearest
    distance directly, instead of this function fetching the same data from OneMap a second time.
    Left out, it fetches them itself, so this still works standalone.
    """
    distances = {
        "rail": rail_m if rail_m is not None else _nearest_transport_m(hdb_lat, hdb_long, onemap.nearby_mrt_stops),
        "bus": bus_m if bus_m is not None else _nearest_transport_m(hdb_lat, hdb_long, onemap.nearby_bus_stops),
        "hawker": _nearest_amenity_m("hawker", hdb_lat, hdb_long),
        "mall": _nearest_amenity_m("mall", hdb_lat, hdb_long),
        "school": _nearest_amenity_m("school", hdb_lat, hdb_long),
    }
    return float(sum(weight * 100 * np.exp(-distances[key] / decay) for key, (weight, decay) in _WEIGHTS.items()))
