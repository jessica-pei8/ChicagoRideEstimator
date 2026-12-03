"""Fixed, project-scoped responses for the website chatbot."""

from __future__ import annotations

import re
from datetime import datetime


_PROJECT_TOPICS = (
    "taxi",
    "tnp",
    "rideshare",
    "ride share",
    "trip",
    "pickup",
    "dropoff",
    "drop-off",
    "zone",
    "community area",
    "centroid",
    "address",
    "location",
    "geocod",
    "latitude",
    "longitude",
    "map",
    "route",
    "routing",
    "transit",
    "cta",
    "pace",
    "metra",
    "visualization",
    "chart",
    "website",
    "streamlit",
    "chatbot",
    "estimator",
    "project",
    "nominatim",
    "osrm",
    "gtfs",
    "otp",
    "trip data",
    "sample fraction",
    "cost model",
    "model card",
    "validation",
    "mae",
    "time of day",
    "time-of-day",
    "trip time",
    "pickup hour",
    "hour of day",
    "day of week",
    "day-of-week",
    "weekday",
    "weekend",
)

_TRIP_REQUEST = re.compile(
    r"^(?:can you\s+)?(?:please\s+)?(?:compare|estimate|calculate|price)"
    r"(?:\s+(?:(?:a|the)\s+)?(?:(?:taxi|tnp|rideshare)(?:\s+trip)?|trip|costs?))?"
    r"\s+from\s+(?P<pickup>.+?)\s+to\s+(?P<dropoff>.+?)"
    r"(?:\s+on\s+(?P<trip_start>\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?))?"
    r"\s*[?.!]*$",
    re.IGNORECASE,
)


def _mentions(text: str, terms: tuple[str, ...]) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None
        for term in terms
    )


def parse_trip_request(
    message: str,
) -> tuple[str, str, datetime | None] | None:
    """Parse an explicit chat request such as 'Compare from A to B on YYYY-MM-DD HH:MM'."""
    match = _TRIP_REQUEST.fullmatch(" ".join(message.split()))
    if match is None:
        return None
    pickup = match.group("pickup").strip().rstrip(",;")
    dropoff = match.group("dropoff").strip().rstrip(",;")
    if not pickup or not dropoff:
        raise ValueError("Both pickup and drop-off addresses are required.")
    trip_start_text = match.group("trip_start")
    trip_start = datetime.fromisoformat(trip_start_text) if trip_start_text else None
    return pickup, dropoff, trip_start


def project_chat_response(question: str) -> str:
    """Answer supported Chicago estimator topics and refuse unrelated questions."""
    lowered = " ".join(question.casefold().split())
    if not _mentions(lowered, _PROJECT_TOPICS):
        return (
            "I can only answer questions about this Chicago trip-estimate project, "
            "including its costs, locations, routes, data, models, and website. "
            "I can't help with unrelated topics."
        )
    if _mentions(lowered, ("transit", "cta", "pace", "metra", "gtfs", "otp")) or (
        _mentions(lowered, ("train", "bus", "subway"))
        and _mentions(lowered, ("route", "fare", "station", "transit"))
    ):
        return (
            "Transit routing and fares are unavailable until a verified OTP/GTFS router "
            "and current official fare source are configured."
        )
    if _mentions(
        lowered,
        (
            "time of day",
            "time-of-day",
            "trip time",
            "pickup hour",
            "hour of day",
            "day of week",
            "day-of-week",
            "weekday",
            "weekend",
        ),
    ):
        return (
            "Yes, the sample shows cost-per-mile differences by pickup hour and weekday. "
            "For example, TNP median cost per mile was about $6.21 at 5 a.m. and $9.97 "
            "at 5 p.m.; taxi was about $5.67 at 6 a.m. and $6.97 at 5 p.m. These are "
            "descriptive sample patterns, not proof that time caused the price differences. "
            "The selected taxi model uses hour and weekday; the selected TNP model uses "
            "only road distance and duration."
        )
    if _mentions(
        lowered,
        (
            "address",
            "centroid",
            "location",
            "geocod",
            "latitude",
            "longitude",
            "map",
            "pickup",
            "dropoff",
            "drop-off",
            "zone",
            "community area",
        ),
    ):
        return (
            "You can request a trip estimate in the form or chat using "
            "'Compare from [pickup address] to [drop-off address]'; optionally add "
            "'on YYYY-MM-DD HH:MM'. When you submit a trip, an uncached address is "
            "geocoded by Nominatim and "
            "matched to one of Chicago's official community-area polygons. Addresses "
            "outside Chicago are rejected, and an estimate is available only when both "
            "areas have training data for that mode. The resulting coordinates are sent "
            "to public OSRM to estimate the driving route."
        )
    if _mentions(
        lowered,
        ("price", "cost", "estimate", "fare", "taxi", "tnp", "rideshare", "ride share", "trip"),
    ):
        return (
            "Cost estimates use the historical trip total before tips, calculated as "
            "Trip Total minus reported tips. Tips are excluded because they are "
            "discretionary and vary by rider, making pre-tip costs more consistent "
            "to compare. You can compare locations in chat using "
            "'Compare from [pickup address] to [drop-off address]'. Estimates are "
            "historical, not live quotes."
        )
    if _mentions(
        lowered,
        (
            "data",
            "sample",
            "model",
            "weekday",
            "weekend",
            "visualization",
            "chart",
            "report",
        ),
    ):
        return (
            "I can explain this project's trip data, sampling, cost models, and generated "
            "reports. Estimates are based on historical trips; see the README and model "
            "card for the methodology and validation results."
        )
    return (
        "I can help with this project's trip estimator, address matching, routing "
        "limitations, data, or models. I can't answer unrelated questions."
    )
