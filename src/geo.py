"""Geocoding and approximate assignment to observed Chicago trip centroids."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088
MAX_CENTROID_DISTANCE_KM = 2.0
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving"
_last_nominatim_request = 0.0


def _validate_coordinate(latitude: float, longitude: float) -> None:
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError("Latitude and longitude must be finite numbers")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is outside its valid range")


def coordinate_bounds(centroids: pd.DataFrame) -> dict[str, float]:
    """Return the coordinate extent represented by the observed centroid table."""
    required = {"latitude", "longitude"}
    missing_columns = required - set(centroids.columns)
    if missing_columns:
        raise ValueError(f"Centroid table is missing columns: {sorted(missing_columns)}")
    if centroids.empty:
        raise ValueError("Centroid table is empty")
    coordinates = centroids[["latitude", "longitude"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if coordinates.isna().any().any() or not np.isfinite(coordinates.to_numpy()).all():
        raise ValueError("Centroid table contains invalid coordinates")
    if (
        (coordinates["latitude"].lt(-90) | coordinates["latitude"].gt(90)).any()
        or (coordinates["longitude"].lt(-180) | coordinates["longitude"].gt(180)).any()
    ):
        raise ValueError("Centroid table contains coordinates outside valid ranges")
    return {
        "latitude_min": float(coordinates["latitude"].min()),
        "latitude_max": float(coordinates["latitude"].max()),
        "longitude_min": float(coordinates["longitude"].min()),
        "longitude_max": float(coordinates["longitude"].max()),
    }


def validate_coordinate_in_bounds(
    latitude: float, longitude: float, bounds: dict[str, float]
) -> None:
    """Reject coordinates outside the extent represented by observed centroids."""
    _validate_coordinate(latitude, longitude)
    if not (
        bounds["latitude_min"] <= latitude <= bounds["latitude_max"]
        and bounds["longitude_min"] <= longitude <= bounds["longitude_max"]
    ):
        raise ValueError(
            "Location is outside the supported coordinate limits "
            f"(latitude {bounds['latitude_min']:.6f} to {bounds['latitude_max']:.6f}, "
            f"longitude {bounds['longitude_min']:.6f} to {bounds['longitude_max']:.6f})."
        )


def get_road_route(
    start_latitude: float,
    start_longitude: float,
    end_latitude: float,
    end_longitude: float,
    *,
    user_agent: str,
) -> dict[str, float]:
    """Fetch road distance and estimated duration from the public OSRM service."""
    for latitude, longitude in (
        (start_latitude, start_longitude),
        (end_latitude, end_longitude),
    ):
        _validate_coordinate(latitude, longitude)
    if not user_agent.strip():
        raise ValueError("A contact-bearing User-Agent is required for route requests")
    coordinates = (
        f"{start_longitude:.6f},{start_latitude:.6f};"
        f"{end_longitude:.6f},{end_latitude:.6f}"
    )
    request = Request(
        f"{OSRM_ROUTE_URL}/{coordinates}?overview=false&steps=false",
        headers={"User-Agent": user_agent, "Accept": "application/json"},
    )
    with urlopen(request, timeout=20) as response:
        route_data = json.loads(response.read().decode("utf-8"))
    if not isinstance(route_data, dict) or route_data.get("code") != "Ok":
        code = route_data.get("code", "unknown") if isinstance(route_data, dict) else "invalid"
        raise ValueError(f"OSRM could not find a driving route (response: {code}).")
    routes = route_data.get("routes")
    if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict):
        raise ValueError("OSRM returned no driving route for these locations.")
    try:
        distance_m = float(routes[0]["distance"])
        duration_s = float(routes[0]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("OSRM returned an invalid distance or duration.") from exc
    if (
        not math.isfinite(distance_m)
        or not math.isfinite(duration_s)
        or distance_m <= 0
        or duration_s <= 0
    ):
        raise ValueError("OSRM returned an invalid distance or duration.")
    return {
        "distance_mi": distance_m / 1609.344,
        "duration_min": duration_s / 60,
    }


def assign_to_nearest_centroid(
    latitude: float,
    longitude: float,
    centroids: pd.DataFrame,
    max_distance_km: float = MAX_CENTROID_DISTANCE_KM,
) -> dict[str, Any]:
    """Return the closest observed centroid's community area if it is nearby."""
    _validate_coordinate(latitude, longitude)
    if not math.isfinite(max_distance_km) or max_distance_km <= 0:
        raise ValueError("max_distance_km must be a positive finite number")
    required = {"community_area", "latitude", "longitude"}
    missing_columns = required - set(centroids.columns)
    if missing_columns:
        raise ValueError(f"Centroid table is missing columns: {sorted(missing_columns)}")
    if centroids.empty:
        raise ValueError("Centroid table is empty")

    coordinates = centroids[["latitude", "longitude"]].apply(
        pd.to_numeric, errors="coerce"
    )
    valid = coordinates.notna().all(axis=1)
    coordinates = coordinates.loc[valid]
    candidates = centroids.loc[valid]
    if candidates.empty:
        raise ValueError("Centroid table contains no valid coordinates")
    lat1 = np.radians(float(latitude))
    lon1 = np.radians(float(longitude))
    lat2 = np.radians(coordinates["latitude"].to_numpy(dtype=float))
    lon2 = np.radians(coordinates["longitude"].to_numpy(dtype=float))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    )
    distances = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    nearest_position = int(np.argmin(distances))
    distance_km = float(distances[nearest_position])
    nearest = candidates.iloc[nearest_position]
    area = str(nearest["community_area"])
    if distance_km > max_distance_km:
        raise ValueError(
            f"Nearest observed centroid is community area {area}, "
            f"{distance_km:.2f} km away; the {max_distance_km:g} km limit "
            "prevents an unreliable assignment."
        )
    return {
        "community_area": area,
        "centroid_latitude": float(nearest["latitude"]),
        "centroid_longitude": float(nearest["longitude"]),
        "distance_km": distance_km,
    }


def geocode_address(
    address: str,
    *,
    user_agent: str,
    cache_path: Path,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Geocode one address through Nominatim after explicit online consent.

    The cache is keyed by a one-way hash so it does not persist the raw address.
    """
    normalized = " ".join(address.split())
    if not normalized:
        raise ValueError("Address must not be empty")
    if not user_agent.strip():
        raise ValueError("Set NOMINATIM_USER_AGENT to an identifying contact string")
    cache_key = hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(cache, dict):
            raise ValueError(f"Geocoding cache must contain a JSON object: {cache_path}")
    else:
        cache = {}
    if cache_key in cache:
        cached_result = cache[cache_key]
        if not isinstance(cached_result, dict) or not {
            "latitude",
            "longitude",
        }.issubset(cached_result):
            raise ValueError(f"Geocoding cache entry is invalid: {cache_path}")
        result = {
            "latitude": float(cached_result["latitude"]),
            "longitude": float(cached_result["longitude"]),
        }
        _validate_coordinate(result["latitude"], result["longitude"])
        return result
    if not allow_network:
        raise PermissionError(
            "Online geocoding is disabled. Confirm address sharing to use Nominatim."
        )

    global _last_nominatim_request
    elapsed = time.monotonic() - _last_nominatim_request
    if _last_nominatim_request and elapsed < 1.1:
        time.sleep(1.1 - elapsed)
    query = urlencode({"q": normalized, "format": "jsonv2", "limit": 2})
    request = Request(
        f"{NOMINATIM_URL}?{query}",
        headers={"User-Agent": user_agent, "Accept": "application/json"},
    )
    with urlopen(request, timeout=20) as response:
        results = json.loads(response.read().decode("utf-8"))
    _last_nominatim_request = time.monotonic()
    if not results:
        raise ValueError("No matching location found; refine the address and try again")
    if len(results) > 1:
        first, second = results[0], results[1]
        first_importance = float(first.get("importance", 0))
        second_importance = float(second.get("importance", 0))
        first_latitude, first_longitude = float(first["lat"]), float(first["lon"])
        second_latitude, second_longitude = float(second["lat"]), float(second["lon"])
        candidate_frame = pd.DataFrame(
            [
                {"community_area": "first", "latitude": first_latitude, "longitude": first_longitude},
                {"community_area": "second", "latitude": second_latitude, "longitude": second_longitude},
            ]
        )
        separation = _distance_between_candidates(candidate_frame)
        if abs(first_importance - second_importance) < 0.02 and separation > 0.1:
            raise ValueError(
                "The address matches multiple similarly ranked locations; "
                "include city, state, or ZIP code."
            )
    result = {
        "latitude": float(results[0]["lat"]),
        "longitude": float(results[0]["lon"]),
    }
    _validate_coordinate(result["latitude"], result["longitude"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache[cache_key] = result
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return result


def _distance_between_candidates(candidates: pd.DataFrame) -> float:
    first, second = candidates.iloc[0], candidates.iloc[1]
    lat1, lat2 = math.radians(first["latitude"]), math.radians(second["latitude"])
    delta_lat = lat2 - lat1
    delta_lon = math.radians(second["longitude"] - first["longitude"])
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, haversine)))


def nominatim_user_agent() -> str:
    """Get the contact-bearing User-Agent configured by the project owner."""
    return os.environ.get("NOMINATIM_USER_AGENT", "").strip()
