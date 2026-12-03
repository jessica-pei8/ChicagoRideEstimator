"""Parse explicit address-based trip requests from chat messages."""

from __future__ import annotations

import re
from datetime import datetime


_TRIP_REQUEST = re.compile(
    r"^(?:can you\s+)?(?:please\s+)?(?:compare|estimate|calculate|price)"
    r"(?:\s+(?:(?:a|the)\s+)?(?:(?:taxi|tnp|rideshare)(?:\s+trip)?|trip|costs?))?"
    r"\s+from\s+(?P<pickup>.+?)\s+to\s+(?P<dropoff>.+?)"
    r"(?:\s+on\s+(?P<trip_start>\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?))?"
    r"\s*[?.!]*$",
    re.IGNORECASE,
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
