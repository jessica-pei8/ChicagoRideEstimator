"""Local cost-estimate CLI; transit is explicitly unavailable without OTP."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from final_project import estimate_cost


MODEL_PATH = PROJECT_ROOT / "models" / "cost_models.joblib"


def compare_trip(
    models: dict,
    distance_mi: float,
    duration_min: float,
    start_time: str,
    pickup_zone: str,
    dropoff_zone: str,
) -> dict[str, dict[str, float] | str]:
    """Estimate car-mode costs; do not fabricate an unconfigured transit quote."""
    result: dict[str, dict[str, float] | str] = {}
    for mode in ("taxi", "tnp"):
        result[mode] = estimate_cost(
            models, mode, distance_mi, duration_min, start_time, pickup_zone, dropoff_zone
        )
    result["transit"] = (
        "Unavailable: configure a verified OTP/GTFS router and fare source to request transit."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate historical taxi and rideshare costs for Chicago community areas."
    )
    parser.add_argument("--distance-mi", type=float)
    parser.add_argument("--duration-min", type=float)
    parser.add_argument("--start-time", help="Local date/time, e.g. 2026-12-01 08:30")
    parser.add_argument("--pickup-zone", help="Chicago community-area ID")
    parser.add_argument("--dropoff-zone", help="Chicago community-area ID")
    args = parser.parse_args()
    if not MODEL_PATH.is_file():
        parser.error("Trained models are missing; run `python src/final_project.py` first.")
    if args.pickup_zone is None:
        args.pickup_zone = input("Pickup community-area ID: ").strip()
    if args.dropoff_zone is None:
        args.dropoff_zone = input("Drop-off community-area ID: ").strip()
    if args.distance_mi is None:
        args.distance_mi = float(input("Road distance (miles): ").strip())
    if args.duration_min is None:
        args.duration_min = float(input("Road travel time (minutes): ").strip())
    if args.start_time is None:
        default_time = datetime.now().strftime("%Y-%m-%d %H:%M")
        args.start_time = input(f"Trip date/time [{default_time}]: ").strip() or default_time
    models = joblib.load(MODEL_PATH)
    result = compare_trip(
        models,
        args.distance_mi,
        args.duration_min,
        args.start_time,
        args.pickup_zone,
        args.dropoff_zone,
    )
    print("\nMode      Estimated cost              Travel time")
    print("-" * 56)
    for mode in ("taxi", "tnp"):
        estimate = result[mode]
        assert isinstance(estimate, dict)
        print(
            f"{mode.title():<9} ${estimate['estimate']:.2f} "
            f"(${estimate['low']:.2f}-${estimate['high']:.2f})"
            f"{' ' * 11}{args.duration_min:g} min"
        )
    print(f"Transit:  {result['transit']}")
    cheapest = min(("taxi", "tnp"), key=lambda mode: result[mode]["estimate"])
    print(f"Cheapest available: {cheapest}. Both car options use the supplied road-time estimate.")
    print("Caveat: estimates use historical local trips and are not live prices.")


if __name__ == "__main__":
    main()
