"""Geocoding, Chicago community-area matching, and road routing."""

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

import pandas as pd
from shapely import from_wkt
from shapely.errors import GEOSException
from shapely.geometry import Point


EARTH_RADIUS_KM = 6371.0088
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_ROUTE_URL = "https://router.project-osrm.org/route/v1/driving"
_last_nominatim_request = 0.0


def load_community_areas(boundary_path: Path) -> pd.DataFrame:
    """Load and validate Chicago's official community-area boundary polygons."""
    frame = pd.read_csv(boundary_path, dtype="string")
    required = {"AREA_NUMBE", "COMMUNITY", "the_geom"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Community-area boundary file is missing columns: {sorted(missing_columns)}"
        )
    area_numbers = pd.to_numeric(frame["AREA_NUMBE"], errors="coerce")
    valid_area_numbers = (
        area_numbers.between(1, 77) & area_numbers.mod(1).eq(0)
    )
    if not valid_area_numbers.all():
        raise ValueError("Community-area boundary file contains invalid area numbers")
    frame["community_area"] = area_numbers.astype("int64").astype("string")
    if frame["community_area"].duplicated().any():
        raise ValueError("Community-area boundary file contains duplicate area numbers")
    if set(frame["community_area"]) != {str(area) for area in range(1, 78)}:
        raise ValueError(
            "Community-area boundary file must contain all 77 Chicago areas"
        )
    if frame[["COMMUNITY", "the_geom"]].isna().any().any():
        raise ValueError("Community-area boundary file contains missing names or geometry")
    try:
        geometries = from_wkt(frame["the_geom"].to_numpy(dtype=str))
    except GEOSException as exc:
        raise ValueError("Community-area boundary file contains invalid WKT geometry") from exc
    if any(
        geometry.is_empty
        or not geometry.is_valid
        or geometry.geom_type not in {"Polygon", "MultiPolygon"}
        for geometry in geometries
    ):
        raise ValueError("Community-area boundary file contains invalid polygon geometry")
    return pd.DataFrame(
        {
            "community_area": frame["community_area"].to_numpy(),
            "community_name": frame["COMMUNITY"].to_numpy(),
            "geometry": geometries,
        }
    )


def assign_to_community_area(
    latitude: float,
    longitude: float,
    community_areas: pd.DataFrame,
) -> dict[str, Any]:
    """Match coordinates to an official area polygon or reject out-of-city points."""
    _validate_coordinate(latitude, longitude)
    required = {"community_area", "community_name", "geometry"}
    missing_columns = required - set(community_areas.columns)
    if missing_columns:
        raise ValueError(
            f"Community-area table is missing columns: {sorted(missing_columns)}"
        )
    if community_areas.empty:
        raise ValueError("Community-area boundary table is empty")
    point = Point(float(longitude), float(latitude))
    matches = community_areas.loc[
        community_areas["geometry"].map(lambda geometry: geometry.covers(point))
    ]
    if matches.empty:
        raise ValueError(
            "Location is outside the Chicago community-area boundaries; "
            "use an address within Chicago."
        )
    if len(matches) > 1:
        raise ValueError(
            "Location falls on an ambiguous community-area boundary; "
            "use a nearby address away from the boundary."
        )
    match = matches.iloc[0]
    return {
        "community_area": str(match["community_area"]),
        "community_name": str(match["community_name"]),
        "latitude": float(latitude),
        "longitude": float(longitude),
    }


def _validate_coordinate(latitude: float, longitude: float) -> None:
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError("Latitude and longitude must be finite numbers")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is outside its valid range")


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


def geocode_address(
    address: str,
    *,
    user_agent: str,
    cache_path: Path,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Geocode one address through Nominatim when network access is enabled.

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
