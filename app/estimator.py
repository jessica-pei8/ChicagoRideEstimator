"""Streamlit address-to-community-area taxi/TNP cost comparison chatbot."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st
from shapely.geometry import mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from chat_responses import parse_trip_request
from final_project import estimate_cost
from gemini_chat import (
    DEFAULT_GEMINI_MODEL,
    GeminiChatError,
    generate_project_answer,
    load_project_context,
)
from geo import (
    assign_to_community_area,
    geocode_address,
    get_road_route,
    load_community_areas,
    nominatim_user_agent,
)

MODEL_PATH = PROJECT_ROOT / "models" / "cost_models.joblib"
BOUNDARY_PATH = PROJECT_ROOT / "data" / "Boundaries.csv"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "geocode_cache.json"

st.title("Chicago Trip Cost Chat")
st.write(
    "Enter pickup and drop-off addresses to estimate historical taxi and rideshare costs."
)
st.info(
    "Address matching uses the official Chicago community-area boundaries. "
    "Estimates are available only for pickup and drop-off areas represented in the "
    "model's training data. "
    "Submitting a comparison may send uncached addresses to Nominatim and sends the "
    "resulting coordinates to public OSRM for road distance and duration. Route duration "
    "is not live traffic."
)
st.info(
    "Project questions that are not trip-estimate requests are sent to Google Gemini "
    "for an answer. Google says free-tier prompts may be used to improve its products; "
    "avoid sending sensitive information. Structured trip-estimate requests are handled "
    "separately by this app."
)

@st.cache_resource
def load_resources() -> tuple[dict, pd.DataFrame]:
    return joblib.load(MODEL_PATH), load_community_areas(BOUNDARY_PATH)


models, community_areas = load_resources()


def compare_trip_addresses(
    pickup_address: str,
    dropoff_address: str,
    trip_start: datetime | None = None,
) -> dict[str, Any]:
    """Geocode, route, and estimate one address pair using the shared app flow."""
    user_agent = nominatim_user_agent()
    if not user_agent:
        raise ValueError(
            "Set the `NOMINATIM_USER_AGENT` environment variable to an identifying "
            "project/contact string before geocoding."
        )
    pickup_point = geocode_address(
        pickup_address,
        user_agent=user_agent,
        cache_path=CACHE_PATH,
        allow_network=True,
    )
    dropoff_point = geocode_address(
        dropoff_address,
        user_agent=user_agent,
        cache_path=CACHE_PATH,
        allow_network=True,
    )
    pickup = assign_to_community_area(
        pickup_point["latitude"], pickup_point["longitude"], community_areas
    )
    dropoff = assign_to_community_area(
        dropoff_point["latitude"], dropoff_point["longitude"], community_areas
    )
    route = get_road_route(
        pickup_point["latitude"],
        pickup_point["longitude"],
        dropoff_point["latitude"],
        dropoff_point["longitude"],
        user_agent=user_agent,
    )
    requested_start = trip_start or datetime.now()
    taxi = estimate_cost(
        models,
        "taxi",
        route["distance_mi"],
        route["duration_min"],
        requested_start,
        pickup["community_area"],
        dropoff["community_area"],
    )
    tnp = estimate_cost(
        models,
        "tnp",
        route["distance_mi"],
        route["duration_min"],
        requested_start,
        pickup["community_area"],
        dropoff["community_area"],
    )
    return {
        "pickup": {**pickup, **pickup_point},
        "dropoff": {**dropoff, **dropoff_point},
        "taxi": taxi,
        "tnp": tnp,
        "trip_start": requested_start,
        "distance_mi": route["distance_mi"],
        "duration_min": route["duration_min"],
    }


def comparison_response(result: dict[str, Any]) -> str:
    """Format the result for either the form submission or chat."""
    taxi = result["taxi"]
    tnp = result["tnp"]
    cheapest_mode = "Taxi" if taxi["estimate"] <= tnp["estimate"] else "TNP"
    return (
        f"For {result['trip_start']:%Y-%m-%d %H:%M}, taxi is about "
        f"${taxi['estimate']:.2f} (${taxi['low']:.2f}-${taxi['high']:.2f}); "
        f"TNP is about ${tnp['estimate']:.2f} "
        f"(${tnp['low']:.2f}-${tnp['high']:.2f}). {cheapest_mode} is the "
        f"cheaper available option. The OSRM route is {result['distance_mi']:.1f} "
        f"road miles and {result['duration_min']:.0f} minutes (not live traffic). "
        f"Pickup is in area {result['pickup']['community_area']} "
        f"({result['pickup']['community_name']}); drop-off is in area "
        f"{result['dropoff']['community_area']} "
        f"({result['dropoff']['community_name']}). Transit is unavailable because "
        "no verified router and fare source are configured. These are historical "
        "estimates, not live prices."
    )


area_features = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {
                "community_area": row.community_area,
                "community_name": row.community_name,
            },
            "geometry": mapping(row.geometry),
        }
        for row in community_areas.itertuples(index=False)
    ],
}
area_bounds = [geometry.bounds for geometry in community_areas["geometry"]]
map_longitude_min = min(bounds[0] for bounds in area_bounds)
map_latitude_min = min(bounds[1] for bounds in area_bounds)
map_longitude_max = max(bounds[2] for bounds in area_bounds)
map_latitude_max = max(bounds[3] for bounds in area_bounds)
cleaning_latitude_min, cleaning_latitude_max = 41.837562, 41.920704
cleaning_longitude_min, cleaning_longitude_max = -87.680469, -87.608829
bounds_outline = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"name": "Community-area coordinate bounds"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [cleaning_longitude_min, cleaning_latitude_min],
                        [cleaning_longitude_max, cleaning_latitude_min],
                        [cleaning_longitude_max, cleaning_latitude_max],
                        [cleaning_longitude_min, cleaning_latitude_max],
                        [cleaning_longitude_min, cleaning_latitude_min],
                    ]
                ],
            },
        }
    ],
}
st.caption(
    f"Official boundaries: {len(community_areas)} community areas. "
    "Training support: "
    + "; ".join(
        f"{mode}: {len(models[mode]['supported_pickup_zones'])} pickup / "
        f"{len(models[mode]['supported_dropoff_zones'])} drop-off areas"
        for mode in ("taxi", "tnp")
    )
    + ". Estimates require training support for both endpoint areas."
)
map_layers = [
    pdk.Layer(
        "GeoJsonLayer",
        data=area_features,
        get_fill_color=[40, 100, 170, 85],
        get_line_color=[20, 50, 100, 240],
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=True,
    ),
    pdk.Layer(
        "GeoJsonLayer",
        data=bounds_outline,
        get_fill_color=[0, 0, 0, 0],
        get_line_color=[255, 0, 0, 255],
        line_width_min_pixels=3,
        stroked=True,
        filled=False,
        pickable=False,
    ),
]
if "last_match" in st.session_state:
    pickup_icon = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="56" '
        'viewBox="0 0 48 56"><path fill="#1677d2" d="M24 0C10.7 0 0 10.7 '
        "0 24c0 14 24 32 24 32s24-18 24-32C48 10.7 37.3 0 24 0z\"/>"
        '<circle cx="24" cy="23" r="8" fill="#fff"/></svg>'
    )
    dropoff_icon = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="56" '
        'viewBox="0 0 48 56"><path fill="#db4437" d="M24 0C10.7 0 0 10.7 '
        "0 24c0 14 24 32 24 32s24-18 24-32C48 10.7 37.3 0 24 0z\"/>"
        '<circle cx="24" cy="23" r="8" fill="#fff"/></svg>'
    )
    matched_points = pd.DataFrame(
        [
            {
                "label": "Pickup",
                "latitude": st.session_state.last_match["pickup"]["latitude"],
                "longitude": st.session_state.last_match["pickup"]["longitude"],
                "icon": {
                    "url": "data:image/svg+xml;charset=utf-8," + quote(pickup_icon),
                    "width": 48,
                    "height": 56,
                    "anchorY": 56,
                },
            },
            {
                "label": "Drop-off",
                "latitude": st.session_state.last_match["dropoff"]["latitude"],
                "longitude": st.session_state.last_match["dropoff"]["longitude"],
                "icon": {
                    "url": "data:image/svg+xml;charset=utf-8," + quote(dropoff_icon),
                    "width": 48,
                    "height": 56,
                    "anchorY": 56,
                },
            },
        ]
    )
    map_layers.append(
        pdk.Layer(
            "IconLayer",
            data=matched_points,
            get_icon="icon",
            get_position="[longitude, latitude]",
            get_size=4,
            size_scale=8,
            pickable=True,
        )
    )
st.pydeck_chart(
    pdk.Deck(
        layers=map_layers,
        initial_view_state=pdk.ViewState(
            latitude=(map_latitude_min + map_latitude_max) / 2,
            longitude=(map_longitude_min + map_longitude_max) / 2,
            zoom=8.5,
        ),
        tooltip={"text": "Area {community_area}: {community_name}"},
    ),
    width="stretch",
)
st.caption(
    "Red outline shows the downtown Chicago bounds which the data is filtered by: "
    f"longitude {cleaning_longitude_min:.6f} to {cleaning_longitude_max:.6f}, "
    f"latitude {cleaning_latitude_min:.6f} to {cleaning_latitude_max:.6f}."
)
if "last_match" in st.session_state:
    st.caption("Pickup pins are blue and drop-off pins are red; hover over a pin to see its label.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I can compare historical taxi and TNP costs. Enter trip details below. "
                "I cannot provide a transit itinerary or fare yet."
            ),
        }
    ]
if "gemini_history" not in st.session_state:
    st.session_state.gemini_history = []

with st.form("trip_request"):
    st.subheader("Trip details")
    pickup_address = st.text_input("Pickup address or place")
    dropoff_address = st.text_input("Drop-off address or place")
    today = datetime.now()
    trip_date = st.date_input("Trip date", value=today.date())
    trip_time = st.time_input("Trip time", value=today.time().replace(second=0, microsecond=0))
    submitted = st.form_submit_button("Compare trip")

if submitted:
    if not pickup_address.strip() or not dropoff_address.strip():
        st.error("Enter both a pickup and a drop-off address.")
    else:
        try:
            result = compare_trip_addresses(
                pickup_address.strip(),
                dropoff_address.strip(),
                datetime.combine(trip_date, trip_time),
            )
        except (OSError, PermissionError, ValueError) as exc:
            st.error(f"Could not compare this trip: {exc}")
        else:
            st.session_state.messages.extend(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Compare {pickup_address} to {dropoff_address} "
                            f"on {result['trip_start']:%Y-%m-%d %H:%M}."
                        ),
                    },
                    {"role": "assistant", "content": comparison_response(result)},
                ]
            )
            st.session_state.last_match = result
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if "last_match" in st.session_state:
    match = st.session_state.last_match
    with st.expander("How the addresses were matched"):
        st.write(
            f"OSRM route estimate: {match['distance_mi']:.1f} road miles and "
            f"{match['duration_min']:.0f} minutes (not live traffic)."
        )
        st.write(
            f"Pickup assigned to area {match['pickup']['community_area']} "
            f"({match['pickup']['community_name']}) by polygon containment."
        )
        st.write(
            f"Drop-off assigned to area {match['dropoff']['community_area']} "
            f"({match['dropoff']['community_name']}) by polygon containment."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "mode": "Taxi",
                        "estimated cost": (
                            f"${match['taxi']['estimate']:.2f} "
                            f"(${match['taxi']['low']:.2f}-${match['taxi']['high']:.2f})"
                        ),
                        "travel time": f"{match['duration_min']:g} min",
                    },
                    {
                        "mode": "TNP",
                        "estimated cost": (
                            f"${match['tnp']['estimate']:.2f} "
                            f"(${match['tnp']['low']:.2f}-${match['tnp']['high']:.2f})"
                        ),
                        "travel time": f"{match['duration_min']:g} min",
                    },
                    {
                        "mode": "Transit",
                        "estimated cost": "Unavailable",
                        "travel time": "Unavailable",
                    },
                ]
            ),
            hide_index=True,
            width="stretch",
        )

st.caption(
    "To request an estimate in chat, try: "
    "`Compare from 233 S Wacker Dr, Chicago to 100 W Randolph St, Chicago "
    "on 2026-12-02 18:30`."
)
question = st.chat_input(
    "Ask a project question or compare pickup and drop-off addresses"
)
if question:
    try:
        trip_request = parse_trip_request(question)
    except ValueError as exc:
        response = (
            f"Could not read the trip date or time: {exc}. Use YYYY-MM-DD or "
            "YYYY-MM-DD HH:MM."
        )
    else:
        if trip_request is None:
            try:
                response = generate_project_answer(
                    question,
                    st.session_state.gemini_history,
                    load_project_context(PROJECT_ROOT),
                    api_key=os.environ.get("GEMINI_API_KEY", ""),
                    model=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                )
            except (GeminiChatError, OSError) as exc:
                response = f"Gemini could not answer this question: {exc}"
            else:
                st.session_state.gemini_history.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": response},
                    ]
                )
        else:
            pickup_address, dropoff_address, trip_start = trip_request
            try:
                result = compare_trip_addresses(
                    pickup_address, dropoff_address, trip_start
                )
            except (OSError, PermissionError, ValueError) as exc:
                response = f"Could not compare this trip: {exc}"
            else:
                response = comparison_response(result)
                st.session_state.last_match = result
    st.session_state.messages.extend(
        [{"role": "user", "content": question}, {"role": "assistant", "content": response}]
    )
    st.rerun()

st.caption(
    "Geocoding: © OpenStreetMap contributors. Routing uses public OSRM; "
    "submitting a trip sends route coordinates. Route duration is not live traffic."
)
