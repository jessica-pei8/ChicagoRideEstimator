import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from shapely import to_wkt
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chat_responses import parse_trip_request, project_chat_response  # noqa: E402
from final_project import estimate_cost, standardize_and_clean  # noqa: E402
from geo import (  # noqa: E402
    assign_to_community_area,
    geocode_address,
    get_road_route,
    load_community_areas,
)


def trip_row(mode: str, trip_id: str, **overrides: str) -> dict[str, str]:
    row = {
        "mode": mode,
        "Trip ID": trip_id,
        "Trip Start Timestamp": "01/02/2025 08:00:00 AM",
        "Trip End Timestamp": "01/02/2025 08:20:00 AM",
        "Trip Seconds": "1200",
        "Trip Miles": "5",
        "Pickup Community Area": "8",
        "Dropoff Community Area": "32",
        "Fare": "$15.00",
        "Tips": "$0.00",
        "Tip": "$0.00",
        "Tolls": "$0.00",
        "Extras": "$1.00",
        "Additional Charges": "$1.00",
        "Trip Total": "$16.00",
        "Shared Trip Match": "false",
        "Trips Pooled": "1",
        "Percent Time Chicago": "100%",
        "Percent Distance Chicago": "100%",
        "Pickup Centroid Latitude": "41.87",
        "Pickup Centroid Longitude": "-87.65",
        "Dropoff Centroid Latitude": "41.88",
        "Dropoff Centroid Longitude": "-87.64",
    }
    row.update(overrides)
    return row


class CleaningTests(unittest.TestCase):
    def test_cleaning_keeps_citywide_areas_without_coordinate_columns(self) -> None:
        row = trip_row(
            "taxi",
            "citywide",
            **{
                "Pickup Community Area": "1.0",
                "Dropoff Community Area": "77",
                "Pickup Centroid Latitude": "41.0",
                "Pickup Centroid Longitude": "-87.0",
            },
        )
        for column in (
            "Pickup Centroid Latitude",
            "Pickup Centroid Longitude",
            "Dropoff Centroid Latitude",
            "Dropoff Centroid Longitude",
        ):
            row.pop(column)
        clean, _ = standardize_and_clean(pd.DataFrame([row]))
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean.iloc[0]["pickup_zone"], "1")
        self.assertEqual(clean.iloc[0]["dropoff_zone"], "77")

    def test_cleaning_rejects_invalid_community_area_ids(self) -> None:
        rows = [
            trip_row("taxi", "valid"),
            trip_row("taxi", "zero", **{"Pickup Community Area": "0"}),
            trip_row("taxi", "out-of-range", **{"Dropoff Community Area": "78"}),
            trip_row("taxi", "fractional", **{"Pickup Community Area": "1.5"}),
        ]
        clean, quality = standardize_and_clean(pd.DataFrame(rows))
        self.assertEqual(len(clean), 1)
        taxi_quality = quality.set_index("mode").loc["taxi"]
        self.assertEqual(taxi_quality["invalid_community_area_removed"], 3)

    def test_cost_target_uses_trip_total_before_tip_for_both_modes(self) -> None:
        rows = [
            trip_row(
                "taxi",
                "taxi-pre-tip",
                Fare="$8.50",
                Tips="$2.40",
                Extras="$0.00",
                **{"Trip Total": "$11.40", "Tolls": "$0.00"},
            ),
            trip_row(
                "tnp",
                "tnp-pre-tip",
                Fare="$14.00",
                Tip="$2.00",
                **{"Additional Charges": "$3.00", "Trip Total": "$19.00"},
            ),
        ]
        clean, _ = standardize_and_clean(pd.DataFrame(rows))
        targets = clean.set_index("mode")["target_cost"]
        self.assertEqual(float(targets["taxi"]), 9.0)
        self.assertEqual(float(targets["tnp"]), 17.0)

    def test_cleaning_rejects_bad_trips_and_keeps_shared_flag(self) -> None:
        rows = [
            trip_row("taxi", "ok"),
            trip_row("taxi", "zero-distance", **{"Trip Miles": "0"}),
            trip_row("taxi", "zero-duration", **{"Trip Seconds": "0"}),
            trip_row("taxi", "negative-fare", Fare="-$1"),
            trip_row("taxi", "high-speed", **{"Trip Miles": "50", "Trip Seconds": "1200"}),
            trip_row("taxi", "too-long", **{"Trip Seconds": "15000"}),
            trip_row("taxi", "missing-zone", **{"Pickup Community Area": ""}),
            trip_row(
                "tnp", "shared", **{"Shared Trip Match": "true", "Trips Pooled": "2"}
            ),
            trip_row("tnp", "outside", **{"Percent Time Chicago": "50%"}),
        ]
        clean, quality = standardize_and_clean(pd.DataFrame(rows))
        self.assertEqual(len(clean), 2)
        taxi_quality = quality.set_index("mode").loc["taxi"]
        self.assertEqual(taxi_quality["rows_out"], 1)
        self.assertEqual(taxi_quality["invalid_distance_duration_fare_removed"], 5)
        self.assertEqual(taxi_quality["missing_or_unparseable_removed"], 0)
        self.assertEqual(taxi_quality["invalid_community_area_removed"], 1)
        tnp_shared = clean.loc[clean["mode"].eq("tnp")].iloc[0]
        self.assertTrue(bool(tnp_shared["is_shared"]))
        self.assertEqual(float(tnp_shared["target_cost"]), 16.0)


class EstimateTests(unittest.TestCase):
    def test_estimate_returns_nonnegative_point_and_interval(self) -> None:
        class Predictor:
            def predict(self, frame: pd.DataFrame) -> list[float]:
                return [20.0]

        model = {
            "taxi": {
                "model": Predictor(),
                "residual_quantiles": (-4.0, 5.0),
            }
        }
        result = estimate_cost(
            model, "taxi", 4, 20, "2025-03-01 08:30", "8", "32"
        )
        self.assertEqual(result, {"estimate": 20.0, "low": 16.0, "high": 25.0})
        with self.assertRaises(ValueError):
            estimate_cost(model, "car", 4, 20, "2025-03-01", "8", "32")

    def test_estimate_rejects_areas_absent_from_training(self) -> None:
        class Predictor:
            def predict(self, frame: pd.DataFrame) -> list[float]:
                return [20.0]

        model = {
            "taxi": {
                "model": Predictor(),
                "residual_quantiles": (-4.0, 5.0),
                "supported_pickup_zones": ["8"],
                "supported_dropoff_zones": ["32"],
            }
        }
        with self.assertRaisesRegex(ValueError, "no taxi pickup trips"):
            estimate_cost(model, "taxi", 4, 20, "2025-03-01", "77", "32")


class ChatResponseTests(unittest.TestCase):
    def test_chat_trip_request_parses_addresses_and_optional_datetime(self) -> None:
        request = parse_trip_request(
            "Compare a trip from 233 S Wacker Dr, Chicago to "
            "100 W Randolph St, Chicago on 2026-12-02 18:30"
        )
        self.assertIsNotNone(request)
        pickup, dropoff, trip_start = request
        self.assertEqual(pickup, "233 S Wacker Dr, Chicago")
        self.assertEqual(dropoff, "100 W Randolph St, Chicago")
        self.assertEqual(trip_start.isoformat(), "2026-12-02T18:30:00")

    def test_chat_trip_request_defaults_datetime_and_ignores_questions(self) -> None:
        request = parse_trip_request(
            "Estimate taxi from 233 S Wacker Dr to 100 W Randolph St"
        )
        self.assertIsNotNone(request)
        self.assertIsNone(request[2])
        self.assertIsNone(parse_trip_request("How are pickup zones assigned?"))

    def test_chat_trip_request_rejects_invalid_datetime(self) -> None:
        with self.assertRaises(ValueError):
            parse_trip_request(
                "Compare from 233 S Wacker Dr to 100 W Randolph St on 2026-99-99"
            )

    def test_chatbot_refuses_unrelated_questions(self) -> None:
        for question in (
            "What's the weather forecast?",
            "What is the cost of groceries?",
            "How do I train a dog?",
        ):
            with self.subTest(question=question):
                response = project_chat_response(question)
                self.assertIn(
                    "only answer questions about this Chicago trip-estimate project",
                    response,
                )
                self.assertIn("can't help with unrelated topics", response)

    def test_chatbot_answers_project_topics(self) -> None:
        response = project_chat_response("How are pickup zones assigned?")
        self.assertIn("official community-area polygons", response)

    def test_chatbot_explains_time_of_day_and_cost_relationship(self) -> None:
        response = project_chat_response("Is time of day related to trip cost?")
        self.assertIn("cost-per-mile differences by pickup hour and weekday", response)
        self.assertIn("not proof that time caused", response)
        self.assertIn("selected TNP model uses only road distance and duration", response)


class GeoTests(unittest.TestCase):
    def test_official_boundaries_assign_area_and_reject_outside_points(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            boundary_path = Path(folder) / "Boundaries.csv"
            pd.DataFrame(
                [
                    {
                        "AREA_NUMBE": str(area),
                        "COMMUNITY": f"AREA {area}",
                        "the_geom": to_wkt(
                            box(-88 + area * 0.01, 41.5, -87.995 + area * 0.01, 41.505)
                        ),
                    }
                    for area in range(1, 78)
                ]
            ).to_csv(boundary_path, index=False)
            community_areas = load_community_areas(boundary_path)
            self.assertEqual(len(community_areas), 77)
            assignment = assign_to_community_area(
                41.502, -87.99, community_areas
            )
            self.assertEqual(assignment["community_area"], "1")
            self.assertEqual(assignment["community_name"], "AREA 1")
            with self.assertRaisesRegex(ValueError, "outside the Chicago"):
                assign_to_community_area(41.0, -87.0, community_areas)

    def test_shared_polygon_border_is_rejected_as_ambiguous(self) -> None:
        community_areas = pd.DataFrame(
            [
                {"community_area": "1", "community_name": "A", "geometry": box(0, 0, 1, 1)},
                {"community_area": "2", "community_name": "B", "geometry": box(1, 0, 2, 1)},
            ]
        )
        with self.assertRaisesRegex(ValueError, "ambiguous community-area boundary"):
            assign_to_community_area(0.5, 1.0, community_areas)

    def test_cached_geocode_is_offline_and_does_not_store_raw_address(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            cache_path = Path(folder) / "geocode_cache.json"
            key = hashlib.sha256(
                "123 example street, chicago".encode("utf-8")
            ).hexdigest()
            cache_path.write_text(
                '{"' + key + '":{"latitude":41.89,"longitude":-87.63}}',
                encoding="utf-8",
            )
            result = geocode_address(
                "123 Example Street, Chicago",
                user_agent="local-project-test",
                cache_path=cache_path,
                allow_network=False,
            )
            self.assertEqual(result, {"latitude": 41.89, "longitude": -87.63})
            self.assertNotIn("123 Example Street", cache_path.read_text(encoding="utf-8"))

    def test_geocoding_requires_explicit_network_consent(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(PermissionError):
                geocode_address(
                    "123 Example Street, Chicago",
                    user_agent="local-project-test",
                    cache_path=Path(folder) / "cache.json",
                )

    @patch("geo.urlopen")
    def test_osrm_route_returns_miles_and_minutes(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = io.BytesIO(
            json.dumps(
                {
                    "code": "Ok",
                    "routes": [{"distance": 1609.344, "duration": 120}],
                }
            ).encode("utf-8")
        )
        result = get_road_route(
            41.892, -87.632, 41.881, -87.633, user_agent="local-project-test"
        )
        self.assertAlmostEqual(result["distance_mi"], 1.0)
        self.assertAlmostEqual(result["duration_min"], 2.0)
        request = mocked_urlopen.call_args.args[0]
        self.assertIn("route/v1/driving/-87.632000,41.892000;-87.633000,41.881000", request.full_url)

    @patch("geo.urlopen")
    def test_osrm_route_reports_missing_driving_route(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = io.BytesIO(
            json.dumps({"code": "NoRoute", "routes": []}).encode("utf-8")
        )
        with self.assertRaisesRegex(ValueError, "could not find a driving route"):
            get_road_route(
                41.892, -87.632, 41.881, -87.633, user_agent="local-project-test"
            )


if __name__ == "__main__":
    unittest.main()
