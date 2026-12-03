# Local data notes

## What is available

The project uses the CSV files already present in `data/`:

| File | Rows sampled from | Trip fields used |
|---|---|---|
| `Taxi_Trips.csv` | Taxi | Start/end timestamps, seconds, miles, fare, tips, tolls, extras, trip total, pickup/drop-off community area |
| `TNP_Trips.csv` | TNP | Start/end timestamps, seconds, miles, fare, tip, additional charges, trip total, shared/pool flags, Chicago-percent fields, community areas |
| `TNP_Trips_pt2.csv` | TNP continuation | Same TNP fields |

These are the actual local CSV headers inspected for this project. The taxi file contains 23 columns and the TNP files contain 24. The pipeline scan found 5,429,389 taxi rows dated 2025-01-01 through 2026-11-01, and 15,379,149 TNP rows dated 2026-01-01 through 2026-10-31. The current local TNP files contain no 2025 trips, so taxi/TNP trends cannot be compared over the same period for 2025. These are local-file observations, not claims about the full City Portal dataset or its update cadence. Exact coverage is recalculated by the pipeline and written to `reports/source_data_summary.csv`.

## Method and caveats

- The CSVs are scanned in chunks and 0.5% is sampled from each chunk with a fixed seed (`42`); TNP files are handled separately, then deduplicated by trip ID. This is a reproducible working sample, not the full population. Monthly and mode counts in reports are sample counts.
- This project did not redownload data or independently retrieve current Socrata metadata. Dataset title/date range, update cadence, privacy-rounding policy, and whether the taxi URL slug is current should be checked against the portal before publication.
- Timestamps are used at their provided precision; trip locations in the cost model are represented using community-area IDs because these are present in both local files. The web app's displayed coordinate rectangle is derived from the observed centroid lookup; it is only a supported-input filter, not an official city boundary.
- Taxi records with missing community areas are excluded. TNP records with missing Chicago-share values or less than 80% of trip time or distance in Chicago are excluded; shared and pooled rides are retained for summaries and flagged, but excluded from the cost models.
- The modeled target is the reported `Trip Total` minus the reported tip (`Tips` for taxi, `Tip` for TNP). Tips are discretionary and vary by rider, so excluding them makes trip costs more consistent to compare. The pre-tip total still includes recorded charges; the original `Trip Total` including tips is retained separately for comparison.
- Cleaning removes rows with missing required fields, nonpositive duration/distance/fare, duration above 240 minutes, or speed above 80 mph. Counts are reported per mode; source-scope counts and cleaned sampled counts are separately identified.
- The current local trip files contain 11 community-area IDs and 93 distinct observed pickup/drop-off coordinate pairs. The pipeline writes these to `data/processed/community_area_centroids.csv` and summarizes them in `reports/centroid_analysis.md`. When the user submits a trip, the website sends uncached addresses to Nominatim, then assigns coordinates to the nearest observed centroid within 2 km. It also checks that the coordinates fall inside the rectangle shown on the map. This is a nearest-point approximation; the dataset is missing most Chicago community-area IDs and official zone polygons, so the assignment can be inaccurate near borders and rejects points too far from the observed locations. It is not authoritative point-in-polygon matching.

The project cannot distinguish causal price drivers or observe live TNP surge quotes.

## Transit and chatbot

No verified OpenTripPlanner instance or local CTA/Pace/Metra GTFS graph is included. Current official fares have not been independently checked here. When a trip is submitted, the web app sends the resulting coordinates to public OSRM for road distance and estimated duration; the route duration is not live traffic. It uses those values with the assigned community-area IDs and requested trip time for taxi/TNP estimates, and explicitly reports transit as unavailable.
