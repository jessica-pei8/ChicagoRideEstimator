"""Streamlit address-to-centroid taxi/TNP cost comparison chatbot."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import pydeck as pdk
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from final_project import estimate_cost
from geo import (
    MAX_CENTROID_DISTANCE_KM,
    assign_to_nearest_centroid,
    coordinate_bounds,
    geocode_address,
    get_road_route,
    nominatim_user_agent,
    validate_coordinate_in_bounds,
)

MODEL_PATH = PROJECT_ROOT / "models" / "cost_models.joblib"
CENTROID_PATH = PROJECT_ROOT / "data" / "processed" / "community_area_centroids.csv"
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "geocode_cache.json"

st.set_page_config(page_title="Chicago Trip Cost Chat", page_icon="🚕", layout="centered")
st.title("Chicago Trip Cost Chat")
st.write(
    "Enter pickup and drop-off addresses to estimate historical taxi and rideshare costs."
)
st.info(
    "Address matching uses the nearest centroid observed in the local trip data, "
    f"within {MAX_CENTROID_DISTANCE_KM:g} km. This is approximate, not a boundary lookup. "
    "Pickup and drop-off coordinates outside the map rectangle are rejected. "
    "Road distance and duration are estimated by public OSRM after separate consent; "
    "the duration is not live traffic."
)

if not MODEL_PATH.is_file() or not CENTROID_PATH.is_file():
    st.error("Project outputs are missing. Run `python src/final_project.py` first.")
    st.stop()


@st.cache_resource
def load_resources() -> tuple[dict, pd.DataFrame]:
    return joblib.load(MODEL_PATH), pd.read_csv(CENTROID_PATH)


models, centroids = load_resources()
bounds = coordinate_bounds(centroids)
st.caption(
    f"Centroid lookup: {centroids['community_area'].nunique()} area IDs and "
    f"{len(centroids)} observed coordinate pairs. Estimates are historical, not live quotes."
)
st.subheader("Supported location area")
st.caption(
    f"Latitude: {bounds['latitude_min']:.6f} to {bounds['latitude_max']:.6f}; "
    f"longitude: {bounds['longitude_min']:.6f} to {bounds['longitude_max']:.6f}. "
    "This rectangle is derived from observed trip centroids, not an official Chicago boundary."
)
centroid_layer = pdk.Layer(
    "ScatterplotLayer",
    data=centroids,
    get_position="[longitude, latitude]",
    get_radius=45,
    get_fill_color=[30, 110, 210, 170],
    pickable=True,
)
bounds_layer = pdk.Layer(
    "PolygonLayer",
    data=[
        {
            "polygon": [
                [bounds["longitude_min"], bounds["latitude_min"]],
                [bounds["longitude_max"], bounds["latitude_min"]],
                [bounds["longitude_max"], bounds["latitude_max"]],
                [bounds["longitude_min"], bounds["latitude_max"]],
                [bounds["longitude_min"], bounds["latitude_min"]],
            ]
        }
    ],
    get_polygon="polygon",
    get_fill_color=[210, 55, 55, 25],
    get_line_color=[190, 35, 35, 220],
    line_width_min_pixels=3,
    stroked=True,
    filled=True,
    pickable=False,
)
map_layers = [bounds_layer, centroid_layer]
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
            latitude=(bounds["latitude_min"] + bounds["latitude_max"]) / 2,
            longitude=(bounds["longitude_min"] + bounds["longitude_max"]) / 2,
            zoom=10,
        ),
        tooltip={"text": "{label}"},
    ),
    width="stretch",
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

with st.form("trip_request"):
    st.subheader("Trip details")
    pickup_address = st.text_input("Pickup address or place")
    dropoff_address = st.text_input("Drop-off address or place")
    today = datetime.now()
    trip_date = st.date_input("Trip date", value=today.date())
    trip_time = st.time_input("Trip time", value=today.time().replace(second=0, microsecond=0))
    consent_to_geocode = st.checkbox(
        "I agree to send these addresses to OpenStreetMap Nominatim for geocoding "
        "(unless an address is already cached locally)."
    )
    consent_to_route = st.checkbox(
        "I agree to send the resulting pickup and drop-off coordinates to public OSRM "
        "to estimate road distance and duration (not live traffic)."
    )
    submitted = st.form_submit_button("Compare trip")

if submitted:
    if not pickup_address.strip() or not dropoff_address.strip():
        st.error("Enter both a pickup and a drop-off address.")
    elif not consent_to_geocode:
        st.warning("No address was sent. Check the consent box before requesting online geocoding.")
    elif not consent_to_route:
        st.warning("No route was requested. Check the OSRM consent box to estimate road distance and duration.")
    else:
        user_agent = nominatim_user_agent()
        if not user_agent:
            st.error(
                "Set the `NOMINATIM_USER_AGENT` environment variable to an identifying "
                "project/contact string before geocoding."
            )
        else:
            try:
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
                validate_coordinate_in_bounds(
                    pickup_point["latitude"], pickup_point["longitude"], bounds
                )
                validate_coordinate_in_bounds(
                    dropoff_point["latitude"], dropoff_point["longitude"], bounds
                )
                pickup = assign_to_nearest_centroid(
                    pickup_point["latitude"], pickup_point["longitude"], centroids
                )
                dropoff = assign_to_nearest_centroid(
                    dropoff_point["latitude"], dropoff_point["longitude"], centroids
                )
                route = get_road_route(
                    pickup_point["latitude"],
                    pickup_point["longitude"],
                    dropoff_point["latitude"],
                    dropoff_point["longitude"],
                    user_agent=user_agent,
                )
                distance_mi = route["distance_mi"]
                duration_min = route["duration_min"]
                trip_start = datetime.combine(trip_date, trip_time)
                taxi = estimate_cost(
                    models,
                    "taxi",
                    distance_mi,
                    duration_min,
                    trip_start,
                    pickup["community_area"],
                    dropoff["community_area"],
                )
                tnp = estimate_cost(
                    models,
                    "tnp",
                    distance_mi,
                    duration_min,
                    trip_start,
                    pickup["community_area"],
                    dropoff["community_area"],
                )
            except (OSError, PermissionError, ValueError) as exc:
                st.error(f"Could not compare this trip: {exc}")
            else:
                trip_text = (
                    f"Compare {pickup_address} to {dropoff_address} "
                    f"on {trip_start:%Y-%m-%d %H:%M}."
                )
                cheapest_mode = "Taxi" if taxi["estimate"] <= tnp["estimate"] else "TNP"
                answer = (
                    f"Taxi is about ${taxi['estimate']:.2f} "
                    f"(${taxi['low']:.2f}-${taxi['high']:.2f}); "
                    f"TNP is about ${tnp['estimate']:.2f} "
                    f"(${tnp['low']:.2f}-${tnp['high']:.2f}). "
                    f"{cheapest_mode} is the cheaper available option. Both car options use "
                    f"the OSRM route estimate ({distance_mi:.1f} road miles, "
                    f"{duration_min:.0f} minutes; no live traffic) and are tied as the "
                    "fastest available options. "
                    "Transit is unavailable because no verified router and fare source are configured. "
                    "These are historical estimates, not live prices."
                )
                st.session_state.messages.extend(
                    [
                        {"role": "user", "content": trip_text},
                        {"role": "assistant", "content": answer},
                    ]
                )
                st.session_state.last_match = {
                    "pickup": {**pickup, **pickup_point},
                    "dropoff": {**dropoff, **dropoff_point},
                    "taxi": taxi,
                    "tnp": tnp,
                    "distance_mi": distance_mi,
                    "duration_min": duration_min,
                }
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
            f"({match['pickup']['distance_km']:.2f} km from nearest observed centroid)."
        )
        st.write(
            f"Drop-off assigned to area {match['dropoff']['community_area']} "
            f"({match['dropoff']['distance_km']:.2f} km from nearest observed centroid)."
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

question = st.chat_input("Ask about the estimates or their limitations")
if question:
    lowered = question.casefold()
    if "transit" in lowered or "train" in lowered or "bus" in lowered:
        response = (
            "Transit routing and fares are unavailable until a verified OTP/GTFS router "
            "and current official fare source are configured."
        )
    elif "address" in lowered or "centroid" in lowered or "location" in lowered:
        response = (
            "With consent, an address is geocoded by Nominatim and matched to the nearest "
            "observed trip centroid. The 2 km limit rejects distant matches; this is not "
            "an official community-area boundary lookup."
        )
    elif "price" in lowered or "cost" in lowered or "estimate" in lowered:
        response = (
            "Cost estimates use historical fare plus mandatory charges, excluding tips. "
            "Fill in the trip form for a taxi/TNP comparison; estimates are not live quotes."
        )
    else:
        response = "Use the trip form above for a cost comparison. I can explain estimates, addresses, or transit limitations."
    st.session_state.messages.extend(
        [{"role": "user", "content": question}, {"role": "assistant", "content": response}]
    )
    st.rerun()

st.caption(
    "Geocoding: © OpenStreetMap contributors. Routing uses public OSRM; "
    "coordinates are sent only after opt-in. Route duration is not live traffic."
)
