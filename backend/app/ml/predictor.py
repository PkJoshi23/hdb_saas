"""Wraps the trained HDB resale-price model (.pkl): a LightGBM model bundled
with its postal-code lookup table, category encodings and feature order.
Mirrors the standalone `predict_price.py` script at the repo root, adapted to
lazy-load the model once per process instead of at import time.
"""

from __future__ import annotations

import math
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from app.ml import accessibility, onemap

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "model" / "hdb_price_model.pkl"
MAX_NEARBY_M = 500  # how far away a stand-in block may be when we don't know the postal code

REQUIRED_FIELDS = ["postal_code", "flat_type", "storey", "flat_model", "floor_area_sqm", "remaining_lease"]
OPTIONAL_FIELDS = ["town", "latitude", "longitude", "asking_price"]

# HDB groups a few URA planning areas (what OneMap's Planning Area Query returns) under one
# town name. Verified against our own sales data: every other planning area shares its name
# with its HDB town outright, so only these two composites need an override.
_TOWN_OVERRIDES = {
    # HDB's "Central Area" town = the URA Central Area sub-region's 11 planning areas.
    "OUTRAM": "CENTRAL AREA", "MUSEUM": "CENTRAL AREA", "NEWTON": "CENTRAL AREA",
    "RIVER VALLEY": "CENTRAL AREA", "SINGAPORE RIVER": "CENTRAL AREA", "MARINA SOUTH": "CENTRAL AREA",
    "MARINA EAST": "CENTRAL AREA", "STRAITS VIEW": "CENTRAL AREA", "ROCHOR": "CENTRAL AREA",
    "ORCHARD": "CENTRAL AREA", "DOWNTOWN CORE": "CENTRAL AREA",
    # HDB's "Kallang/Whampoa" town spans the Kallang planning area plus Whampoa (in Novena's
    # Balestier subzone).
    "KALLANG": "KALLANG/WHAMPOA", "NOVENA": "KALLANG/WHAMPOA",
}


def _clean_flat_type(model: dict, text) -> str:
    """Accepts "4 ROOM", "4-room", "4room", "Executive"..."""
    key = "".join(c for c in str(text).upper() if c.isalnum())
    for name in model["categories"]["flat_type"]:
        if key == "".join(c for c in name if c.isalnum()):
            return name
    raise ValueError(f"Unknown flat type '{text}'. Choose from: {model['categories']['flat_type']}")


def _clean_number(name: str, value):
    """Turns "98", "$600,000" or 98.0 into a number. Empty means "not given"."""
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(str(value).replace(",", "").replace("$", ""))
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a number above 0, not '{value}'")
    return number


def _clean_storey(text) -> str:
    """Accepts a range ("10 TO 12", "10-12") or one floor (11). Returns the range the way the data writes it."""
    match = re.fullmatch(r"(\d+)(?:\s*(?:TO|-)\s*(\d+))?", str(text).strip().upper())
    floors = [int(n) for n in match.groups() if n] if match else []
    if not floors or not 1 <= floors[0] <= floors[-1] <= 51 or floors[-1] - floors[0] > 4:
        raise ValueError(f"Unknown storey '{text}'. Use a range like '10 TO 12' or a floor number, up to 51.")
    start = (sum(floors) // len(floors) - 1) // 3 * 3 + 1
    return f"{start:02d} TO {start + 2:02d}"


def _clean_lease(text) -> int:
    """Accepts years (61 or 61.5) or HDB's wording ("61 years 04 months"). Returns whole years, like the data."""
    match = re.fullmatch(r"(\d+)(?:\.\d+)?\s*(?:YEARS?)?\s*(?:\d+\s*MONTHS?)?", str(text).strip().upper())
    if not match or not 1 <= int(match[1]) <= 99:
        raise ValueError(f"Unknown remaining lease '{text}'. Use years, like 61, or '61 years 04 months'.")
    return int(match[1])


# Which of the model's 15 input features are meaningful to show a user as a "driver" of
# their price, and how to describe each one's own value. hdb_lat/hdb_long (raw
# coordinates) and resale_month/resale_year (a calendar index) are real model inputs but
# not something a user can read as a reason - deliberately excluded even if LightGBM finds
# them to contribute.
EXPLAINABLE_FEATURES = {
    "flat_type": lambda v: f"the flat type ({str(v).title()})",
    "flat_model": lambda v: f"the flat model ({str(v).title()})",
    "floor_area_sqm": lambda v: f"the floor area ({float(v):.0f} sqm)",
    "storey_range": lambda v: f"the floor ({str(v).replace(' TO ', '-')})",
    "remaining_lease_years": lambda v: f"the remaining lease ({float(v):.0f} years)",
    "town": lambda v: f"the town ({str(v).title()})",
    "onemap_bus_count_100m": lambda v: f"bus stops nearby ({float(v):.0f} within 100m)",
    "onemap_bus_count_300m": lambda v: f"bus stops nearby ({float(v):.0f} within 300m)",
    "onemap_mrt_count_500m": lambda v: f"MRT stations nearby ({float(v):.0f} within 500m)",
    "onemap_mrt_count_1km": lambda v: f"MRT stations nearby ({float(v):.0f} within 1km)",
    "overall_accessibility_score": lambda v: "overall transport accessibility",
}


def _top_price_drivers(features: list[str], values: dict, contrib_row, top_n: int = 3) -> list[dict]:
    """The top `top_n` features (by absolute dollar impact) behind a price, from a
    LightGBM pred_contrib row for the same input `finalize()` just priced normally.

    Each feature's dollar figure is independent and approximate - pred_contrib's
    contributions are additive in log-space (the model predicts log(price)), not dollars,
    so a single feature's impact is computed as exp(bias + its own contribution) -
    exp(bias) against the contribution row's own bias/expected-value term. These
    per-feature deltas are each a reasonable "how much did this alone move the price"
    estimate, but - because exp() is nonlinear - they don't sum exactly to the total price
    swing the way a plain cost breakdown would. Only EXPLAINABLE_FEATURES are considered;
    everything else in `features` (raw lat/long, the resale month/year index) is skipped
    even if it has a large contribution, since it isn't something a user can read as a
    reason for the price.
    """
    bias = float(contrib_row[-1])
    base_price = math.exp(bias)
    drivers = []
    for name, contrib in zip(features, contrib_row[:-1]):
        label_fn = EXPLAINABLE_FEATURES.get(name)
        if label_fn is None:
            continue
        approx_impact = math.exp(bias + float(contrib)) - base_price
        drivers.append({"feature": name, "label": label_fn(values[name]), "approx_impact": round(approx_impact)})
    drivers.sort(key=lambda d: abs(d["approx_impact"]), reverse=True)
    return drivers[:top_n]


def _distance_m(lat1, lon1, lat2, lon2) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def _with_walking_route(lat: float, lon: float, amenity: dict | None) -> dict | None:
    """Replaces a nearest-amenity's straight-line distance_m with the real walking distance,
    duration and path from OneMap's routing API - falls back to the straight-line distance
    already on `amenity` if OneMap can't route between the two points (or isn't reachable)."""
    if amenity is None:
        return None
    try:
        route = onemap.walking_route(lat, lon, amenity["lat"], amenity["lon"])
    except (RuntimeError, requests.RequestException):
        route = None
    if route is None:
        return amenity
    return {**amenity, "distance_m": route["distance_m"], "duration_s": route["duration_s"], "route_geometry": route["geometry"]}


def _fetch_walking_routes(lat: float, lon: float, amenities: dict) -> dict:
    """Augments every nearest-amenity result with a real walking route, concurrently since
    each is an independent OneMap call with nothing to wait on the others for."""
    with ThreadPoolExecutor(max_workers=max(len(amenities), 1)) as pool:
        futures = {key: pool.submit(_with_walking_route, lat, lon, value) for key, value in amenities.items()}
        return {key: future.result() for key, future in futures.items()}


class PricePredictor:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._model: dict | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No model found at {self.model_path}. Drop your trained .pkl there."
            )
        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> dict:
        if self._model is None:
            self.load()
        return self._model

    def warm_up(self) -> None:
        """Loads the model now rather than lazily on the first request - see main.py's startup hook."""
        self._ensure_loaded()

    def lookup_postal_code(self, postal_code: str) -> dict | None:
        """Step 1 of the form: what we know about a block, before the user picks a flat. None if we don't know it."""
        model = self._ensure_loaded()
        block = model["blocks_by_postal_code"].get(str(postal_code).strip().zfill(6))
        if block is None:
            return None
        return {
            "address": block["address"], "town": block["town"],
            "latitude": block["hdb_lat"], "longitude": block["hdb_long"],
            "nearby": {name: block[name] for name in ("onemap_bus_count_100m", "onemap_bus_count_300m", "onemap_mrt_count_500m",
                                                      "onemap_mrt_count_1km", "overall_accessibility_score")},
            "remaining_lease_years": block["remaining_lease_years"],
            "flat_types": block["flats"],  # for the dropdown, each with its usual flat model and size
            "storey_ranges": [f"{n:02d} TO {n + 2:02d}" for n in range(1, block["top_storey"] + 1, 3)],  # highest sale so far
        }

    def _geocode(self, postal_code: str) -> tuple[float, float]:
        """Looks up a postal code's lat/long via OneMap, for a block not in our own sales data."""
        try:
            result = onemap.geocode_postal_code(postal_code)
        except RuntimeError as e:
            raise ValueError(f"Postal code {postal_code} is not in our sales data. {e}") from e
        except requests.RequestException as e:
            raise ValueError(
                f"Postal code {postal_code} is not in our sales data, and OneMap couldn't be reached ({e}). "
                "Pass latitude and longitude yourself."
            ) from e
        if result is None:
            raise ValueError(f"Postal code {postal_code} is not in our sales data, and OneMap doesn't recognize it either.")
        return result

    def _fetch_live_data(self, lat: float, lon: float, need_town: bool):
        """Runs every live OneMap lookup this point needs - the planning area (only if town wasn't
        given) and every bus/MRT stop within MAX_RADIUS_M - concurrently, since they're independent
        network calls with nothing to wait on each other for. Bus/MRT are each fetched only once,
        at the one radius wide enough to serve both the model's proximity-count features and the
        accessibility score's nearest-distance ones, rather than once per use.
        """
        with ThreadPoolExecutor(max_workers=3) as pool:
            area_future = pool.submit(onemap.planning_area, lat, lon) if need_town else None
            bus_future = pool.submit(onemap.nearby_bus_stops, lat, lon, radius_m=accessibility.MAX_RADIUS_M)
            mrt_future = pool.submit(onemap.nearby_mrt_stops, lat, lon, radius_m=accessibility.MAX_RADIUS_M)
            try:
                bus_stops, mrt_stops = bus_future.result(), mrt_future.result()
                area = area_future.result() if area_future else None
            except RuntimeError as e:
                raise ValueError(str(e)) from e
            except requests.RequestException as e:
                raise ValueError(f"OneMap couldn't be reached ({e}).") from e
        return area, bus_stops, mrt_stops

    def _bucket_transport(self, lat: float, lon: float, bus_stops: list[dict], mrt_stops: list[dict]):
        """The model's bus/MRT proximity-count features, plus each type's single nearest distance
        for the accessibility score - both derived from the one fetch in _fetch_live_data."""
        bus_m = [_distance_m(lat, lon, s["lat"], s["lon"]) for s in bus_stops]
        mrt_m = [_distance_m(lat, lon, s["lat"], s["lon"]) for s in mrt_stops]
        counts = {
            "onemap_bus_count_300m": sum(1 for d in bus_m if d <= 300),
            "onemap_bus_count_100m": sum(1 for d in bus_m if d <= 100),
            "onemap_mrt_count_1km": sum(1 for d in mrt_m if d <= 1000),
            "onemap_mrt_count_500m": sum(1 for d in mrt_m if d <= 500),
        }
        return counts, min(bus_m, default=accessibility.MAX_RADIUS_M), min(mrt_m, default=accessibility.MAX_RADIUS_M)

    def _find_block(self, model: dict, postal_code: str, flat_type: str, lat: float, lon: float):
        """The nearest block with comparable sales, plus whether it had to stand in for the exact postal code
        (meaning its own storey/town/lease shouldn't be compared against the user's answers - they're for a
        different block).

        `lat`/`lon` are the postal code's own live-geocoded coordinates (see predict()) - used
        here only to find a comparable block when the postal code itself has no sales data.
        """
        blocks = model["blocks_by_postal_code"]
        if postal_code in blocks:
            block = blocks[postal_code]
            if flat_type not in block["flats"]:
                raise ValueError(f"No {flat_type} has been sold at {block['address']}. Sold there: {list(block['flats'])}")
            return block, False
        metres, near = min(((_distance_m(lat, lon, b["hdb_lat"], b["hdb_long"]), b)
                            for b in blocks.values() if flat_type in b["flats"]), key=lambda pair: pair[0])
        if metres > MAX_NEARBY_M:
            raise ValueError(f"No {flat_type} HDB sales within {MAX_NEARBY_M} m of {postal_code}, so we can't price it.")
        return near, True

    def resolve_fields(self, features: dict) -> dict:
        """Validates and fills in every field the user must confirm before pricing: flat type,
        storey, flat model, floor area, remaining lease (all required - no longer defaulted
        from a comparable block) and town (auto-derived live via OneMap unless given). These
        are the model's first 6 features, in its own order, plus the postal code/lat/long
        needed to place the flat and price it.

        Doesn't touch the live bus/MRT or accessibility lookups, and doesn't run the model -
        see finalize() for that. Splitting it out like this lets a caller (the chat's
        confirm-before-pricing step) show the user these resolved values first.
        """
        model = self._ensure_loaded()

        postal_code = features.get("postal_code")
        flat_type = features.get("flat_type")
        storey = features.get("storey")
        flat_model_in = features.get("flat_model")
        floor_area_in = features.get("floor_area_sqm")
        lease_in = features.get("remaining_lease")
        missing = [
            name for name, value in [
                ("postal_code", postal_code), ("flat_type", flat_type), ("storey", storey),
                ("flat_model", flat_model_in), ("floor_area_sqm", floor_area_in), ("remaining_lease", lease_in),
            ]
            if value in (None, "")
        ]
        if missing:
            raise ValueError(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} required")

        postal_code, flat_type, storey_range = (
            str(postal_code).strip().zfill(6), _clean_flat_type(model, flat_type), _clean_storey(storey)
        )
        floor_area_sqm = _clean_number("floor_area_sqm", floor_area_in)
        lease = _clean_lease(lease_in)
        flat_model = str(flat_model_in).upper().strip()
        if flat_model not in model["categories"]["flat_model"]:
            raise ValueError(f"Unknown flat model '{flat_model}'. Choose from: {model['categories']['flat_model']}")
        asking_price = _clean_number("asking_price", features.get("asking_price"))
        if not re.fullmatch(r"[0-9]{6}", postal_code) or postal_code == "000000":
            raise ValueError("A postal code must be 6 digits")
        if not 20 <= floor_area_sqm <= 400:
            raise ValueError("floor_area_sqm must be between 20 and 400. Is it in square feet? Divide by 10.76.")

        # Location is always live: the caller's own lat/long if given, else OneMap's geocode of the postal code.
        latitude, longitude = features.get("latitude"), features.get("longitude")
        if latitude in (None, "") or longitude in (None, ""):
            lat, lon = self._geocode(postal_code)
        else:
            lat, lon = _clean_number("latitude", latitude), _clean_number("longitude", longitude)
            if not (1.1 < lat < 1.5 and 103.5 < lon < 104.2):
                raise ValueError("latitude and longitude must be in Singapore. Check they aren't swapped.")

        # town: the caller's own choice if given, else OneMap's planning area for this point, mapped
        # to an HDB town name - only a handful of planning areas need the override table for this.
        town = features.get("town")
        if town in (None, ""):
            try:
                area = onemap.planning_area(lat, lon)
            except RuntimeError as e:
                raise ValueError(str(e)) from e
            except requests.RequestException as e:
                raise ValueError(f"OneMap couldn't be reached ({e}).") from e
            town = _TOWN_OVERRIDES.get(area, area) if area else None
            if town not in model["categories"]["town"]:
                raise ValueError(
                    f"Couldn't work out the town for {postal_code} automatically. "
                    f"Please say which town it's in: {model['categories']['town']}"
                )
        else:
            town = str(town).upper().strip()
            if town not in model["categories"]["town"]:
                raise ValueError(f"Unknown town '{town}'. Choose from: {model['categories']['town']}")

        block, is_standin = self._find_block(model, postal_code, flat_type, lat, lon)
        warnings = []
        if not is_standin and int(storey_range[:2]) > block["top_storey"]:
            warnings.append(f"Check the storey: the highest sale we have in this block is around floor {block['top_storey']}.")
        if not is_standin and town != block["town"]:
            warnings.append(f"Check the town: this postal code is usually listed under {block['town']}.")

        typical = block["flats"][flat_type]
        if flat_model not in typical["flat_models_sold"]:
            warnings.append(f"Check the flat model: only {typical['flat_models_sold']} have been sold here for this flat type.")
        smallest, largest = model["usual_size_sqm"][flat_type]
        if not smallest <= floor_area_sqm <= largest and abs(floor_area_sqm - typical["typical_floor_area_sqm"]) > 5:
            warnings.append(f"Check the floor area: {flat_type} flats are usually {smallest:.0f} to {largest:.0f} sqm.")
        if not is_standin and abs(lease - block["remaining_lease_years"]) > 2:
            warnings.append(f"Check the remaining lease: this block should have about {block['remaining_lease_years']} years left.")

        return {
            "postal_code": postal_code, "flat_type": flat_type, "storey_range": storey_range,
            "flat_model": flat_model, "floor_area_sqm": floor_area_sqm, "remaining_lease_years": lease,
            "town": town, "latitude": lat, "longitude": lon,
            "address": block["address"] if not is_standin else None,
            "warnings": warnings, "asking_price": asking_price,
        }

    def finalize(self, resolved: dict) -> dict:
        """Fair resale price for a feature set already resolved (and, in the chat flow,
        confirmed by the user) via resolve_fields() - lat/long and town are taken as final, so
        this never re-derives or re-fetches anything resolve_fields already did. Runs the live
        bus/MRT/accessibility lookups and the model itself."""
        model = self._ensure_loaded()
        lat, lon, town = resolved["latitude"], resolved["longitude"], resolved["town"]
        flat_type, flat_model, storey_range = resolved["flat_type"], resolved["flat_model"], resolved["storey_range"]
        area, lease = resolved["floor_area_sqm"], resolved["remaining_lease_years"]

        block, _ = self._find_block(model, resolved["postal_code"], flat_type, lat, lon)

        # Live proximity features - computed fresh via OneMap for this exact point, not replayed
        # from training time.
        _, bus_stops, mrt_stops = self._fetch_live_data(lat, lon, need_town=False)
        counts, nearest_bus_m, nearest_rail_m = self._bucket_transport(lat, lon, bus_stops, mrt_stops)
        accessibility_score = accessibility.overall_accessibility_score(lat, lon, rail_m=nearest_rail_m, bus_m=nearest_bus_m)
        nearby_amenities = {
            "mrt": accessibility.nearest_of(mrt_stops, lat, lon),
            "mall": accessibility.nearest_amenity("mall", lat, lon),
            "school": accessibility.nearest_amenity("school", lat, lon),
        }
        nearby_amenities = _fetch_walking_routes(lat, lon, nearby_amenities)

        # The model's 15 inputs. The date is the newest month in the data, so prices are at that month's level.
        year, month = map(int, model["newest_month"].split("-"))
        values = {
            **block, **counts, "flat_type": flat_type, "flat_model": flat_model, "floor_area_sqm": area,
            "storey_range": storey_range, "remaining_lease_years": lease, "town": town, "hdb_lat": lat, "hdb_long": lon,
            "resale_month": (year - 2017) * 12 + month - 1, "resale_year": year,
            "overall_accessibility_score": accessibility_score,
        }
        # The model wants numbers in a fixed order; text becomes its position in the saved list
        row = [float(model["categories"][name].index(values[name]) if name in model["categories"] else values[name])
               for name in model["features"]]
        X = np.array([row])
        price = math.exp(model["model"].predict(X)[0])  # the model learned the log of the price
        # A second, essentially free call on the same row - see _top_price_drivers for why this
        # doesn't just reuse the normal predict() above (keeps the headline price's code path
        # untouched rather than deriving it from the contribution sum).
        contrib_row = model["model"].predict(X, pred_contrib=True)[0]
        price_drivers = _top_price_drivers(model["features"], values, contrib_row)

        low, high = model["price_range"].get(flat_type, model["price_range"]["ALL"])
        result = {
            "price": round(price), "price_low": round(price * low), "price_high": round(price * high),
            "estimated_price": round(price),
            "address": resolved.get("address"), "town": town, "flat_type": flat_type,
            "flat_model": flat_model, "floor_area_sqm": area, "storey_range": storey_range, "remaining_lease_years": lease,
            "latitude": lat, "longitude": lon, "nearby": counts,
            "warnings": resolved.get("warnings", []), "price_drivers": price_drivers,
            "nearby_amenities": nearby_amenities,
        }
        asking_price = resolved.get("asking_price")
        if asking_price is not None:
            result["verdict"] = ("good deal" if asking_price < result["price_low"]
                                 else "overpriced" if asking_price > result["price_high"] else "fair")
        return result

    def predict(self, features: dict) -> dict:
        """Fair resale price for one flat in a single call - resolves then prices. `features`
        holds REQUIRED_FIELDS plus any OPTIONAL_FIELDS given. See resolve_fields()/finalize()
        to split this into a confirm-then-price flow instead."""
        return self.finalize(self.resolve_fields(features))


predictor = PricePredictor()
