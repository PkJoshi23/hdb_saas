"""Thin client for OneMap Singapore's APIs - geocodes a postal code and finds
nearby MRT/LRT stations and bus stops, so predictor.py can compute every
location-based model feature (hdb_lat/long, onemap_bus_count_*,
onemap_mrt_count_*) live instead of replaying a precomputed snapshot.

Needs a free OneMap account (https://www.onemap.gov.sg/apidocs/) - register,
then set ONEMAP_EMAIL and ONEMAP_PASSWORD in backend/.env. Without those set,
every function here raises RuntimeError.
"""

from __future__ import annotations

import os
import time

import requests

AUTH_URL = "https://www.onemap.gov.sg/api/auth/post/getToken"
SEARCH_URL = "https://www.onemap.gov.sg/api/common/elastic/search"
NEAREST_MRT_URL = "https://www.onemap.gov.sg/api/public/nearbysvc/getNearestMrtStops"
NEAREST_BUS_URL = "https://www.onemap.gov.sg/api/public/nearbysvc/getNearestBusStops"
PLANNING_AREA_URL = "https://www.onemap.gov.sg/api/public/popapi/getPlanningarea"
THEME_URL = "https://www.onemap.gov.sg/api/public/themesvc/retrieveTheme"
ROUTE_URL = "https://www.onemap.gov.sg/api/public/routingsvc/route"
REQUEST_TIMEOUT = 10  # seconds

_token: str | None = None
_token_expiry: float = 0.0  # unix timestamp


def _get_token() -> str:
    global _token, _token_expiry
    if _token and time.time() < _token_expiry - 3600:  # refresh an hour before it expires
        return _token

    email, password = os.environ.get("ONEMAP_EMAIL"), os.environ.get("ONEMAP_PASSWORD")
    if not email or not password:
        raise RuntimeError(
            "ONEMAP_EMAIL / ONEMAP_PASSWORD aren't set. Register a free account at "
            "https://www.onemap.gov.sg/apidocs/ and put them in backend/.env to look up "
            "postal codes OneMap knows but our sales data doesn't."
        )

    response = requests.post(AUTH_URL, json={"email": email, "password": password}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    _token = data["access_token"]
    _token_expiry = float(data["expiry_timestamp"])
    return _token


def geocode_postal_code(postal_code: str) -> tuple[float, float] | None:
    """The (latitude, longitude) OneMap has for a 6-digit postal code, or None if it has nothing."""
    token = _get_token()
    response = requests.get(
        SEARCH_URL,
        params={"searchVal": postal_code, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": 1},
        headers={"Authorization": token},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        return None
    match = next((r for r in results if r.get("POSTAL") == postal_code), results[0])
    return float(match["LATITUDE"]), float(match["LONGITUDE"])


def _nearby(url: str, latitude: float, longitude: float, radius_m: int) -> list[dict]:
    token = _get_token()
    response = requests.get(
        url,
        params={"latitude": latitude, "longitude": longitude, "radius_in_meters": radius_m},
        headers={"Authorization": token},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json() or []


def nearby_mrt_stops(latitude: float, longitude: float, radius_m: int = 1000) -> list[dict]:
    """MRT/LRT stations within radius_m (OneMap's max is 5000) of a point: [{id, name, lat, lon, road}, ...]."""
    return _nearby(NEAREST_MRT_URL, latitude, longitude, radius_m)


def nearby_bus_stops(latitude: float, longitude: float, radius_m: int = 300) -> list[dict]:
    """Bus stops within radius_m (OneMap's max is 5000) of a point: [{id, name, lat, lon, road}, ...]."""
    return _nearby(NEAREST_BUS_URL, latitude, longitude, radius_m)


def planning_area(latitude: float, longitude: float) -> str | None:
    """The URA planning area a point falls in (one of 55, e.g. "BEDOK", "OUTRAM"), or None if OneMap has none.

    This is a URA planning area, not an HDB town - most (96% in our own sales data) share
    their name with the matching HDB town, but HDB groups a few planning areas together
    under one town name (see predictor.py's _TOWN_OVERRIDES).
    """
    token = _get_token()
    response = requests.get(
        PLANNING_AREA_URL,
        params={"latitude": latitude, "longitude": longitude},
        headers={"Authorization": token},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    results = response.json() or []
    return results[0]["pln_area_n"] if results else None


def walking_route(lat1: float, lon1: float, lat2: float, lon2: float) -> dict | None:
    """The real walking path OneMap finds between two points: {"distance_m", "duration_s",
    "geometry"} - geometry is a standard Google-encoded polyline (OneMap's own docs point
    at Google's polyline utility page for decoding it, rather than a format of their own).
    None if OneMap can't find a route between them (its own 404) - happens rarely, e.g. a
    point with no connected footpath nearby.
    """
    token = _get_token()
    try:
        response = requests.get(
            ROUTE_URL,
            params={"start": f"{lat1},{lon1}", "end": f"{lat2},{lon2}", "routeType": "walk"},
            headers={"Authorization": token},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    data = response.json()
    summary = data["route_summary"]
    return {
        "distance_m": float(summary["total_distance"]),
        "duration_s": float(summary["total_time"]),
        "geometry": data["route_geometry"],
    }


def theme_locations(query_name: str) -> list[dict]:
    """Every point OneMap has for a theme (e.g. "ssot_hawkercentres" for hawker centres):
    [{"name": ..., "lat": ..., "lon": ...}, ...]. The first item in the response is metadata
    about the theme itself, not a point, and is skipped.
    """
    token = _get_token()
    response = requests.get(
        THEME_URL, params={"queryName": query_name}, headers={"Authorization": token}, timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    results = response.json().get("SrchResults") or []
    points = []
    for r in results:
        latlng = r.get("LatLng")
        if not latlng:
            continue
        lat, lon = latlng.split(",")
        points.append({"name": r.get("NAME", ""), "lat": float(lat), "lon": float(lon)})
    return points
