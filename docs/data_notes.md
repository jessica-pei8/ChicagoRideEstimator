# Local data notes

## Inputs

The project reads these local files from `data/`:

| File | Purpose |
|---|---|
| `Taxi_Trips.csv` | Taxi trip records |
| `TNP_Trips.csv` | TNP trip records |
| `TNP_Trips_pt2.csv` | Continuation of the TNP export |
| `Boundaries.csv` | City of Chicago's 77 official community-area polygons |

The boundary CSV must contain `AREA_NUMBE`, `COMMUNITY`, and `the_geom` WKT
columns. The trip exports must retain the City-provided headers used by
`src/final_project.py`. Large trip exports and address-derived caches are
local data and are not committed.

## Sampling and cleaning

- The pipeline scans the trip files in 200,000-row chunks, includes trips
  starting on or after January 1, 2025, and takes a reproducible 1% random
  sample from each in-scope chunk (seed `42`). It deduplicates trip IDs. The
  sample is not a census and does not guarantee every calendar day is present;
  reported counts are sample counts.
- Pickup and drop-off community-area IDs are normalized to integer strings
  and must be valid Chicago area numbers from 1 through 77. No downtown
  coordinate rectangle is applied, so eligible trips throughout Chicago can
  contribute to training when present in the input files. A full scan of the
  current local trip files found only 11 distinct area IDs, so the present
  training data is not citywide. Trip coordinates are not model inputs.
- Cleaning removes rows with missing required values, nonpositive fare,
  distance, or duration, duration above 240 minutes, or average speed above
  80 mph. TNP records are excluded if either Chicago-share field is missing or
  below 80%. Shared or pooled TNP rides are retained for descriptive summaries
  but excluded from cost-model training.
- The target is reported `Trip Total` minus reported tips (`Tips` for taxi,
  `Tip` for TNP). Tips are discretionary; the pre-tip total still includes
  other recorded charges.

## Community-area coverage and address matching

The source trip fields already contain community-area IDs, which are used as
categorical model features. The official boundaries serve a different purpose:
they convert an address geocoded to latitude/longitude into the area ID
required by the model. `src/geo.py` loads and validates the 77 WKT polygons
from `data/Boundaries.csv`, then assigns coordinates by point-in-polygon.
Locations outside the polygons and points that fall ambiguously on a shared
boundary are rejected.

Having a polygon for an area does not mean the model has training examples
there. The chronological model split tracks pickup and drop-off support
separately for taxi and TNP. The website only estimates trips when both
endpoint areas were represented in that mode's training data.
`reports/area_coverage.csv` lists the training-trip counts for all 77 areas and
both endpoints, making any unsupported areas visible.

## Source limitations

The [City privacy story](https://data.cityofchicago.org/stories/s/82d7-i4i2)
explains that precise passenger GPS locations are not published and trip times
are rounded to 15-minute intervals. When a Census Tract and 15-minute window
contains two or fewer unique trips, the location is generalized to the
Community Area level; the City reports that about one-third of Census Tract
values are blank for this reason. Other blank tract values may be missing or
reflect trips outside Chicago. Fares are rounded to the nearest $2.50 and tips
to the nearest $1.00. The model does not use Census Tracts.

The sample is an observational record of trips, not a random sample of all
possible trips or users. Model associations are not causal findings, and
historical estimates are not live fare quotes. Taxi and TNP files also have
different date coverage, so comparisons should be limited to overlapping
periods when making time-based claims.

## Routing and transit

The app displays a notice that submitting a trip sends uncached addresses to
Nominatim for geocoding and coordinates to public OSRM for routing; it does not
show a separate consent checkbox. The geocoding helper itself disables network
access by default, and the website enables it for a submitted comparison. Route
duration is not live traffic. No verified OpenTripPlanner instance, local
CTA/Pace/Metra GTFS graph, or current fare source is configured, so
public-transit routes and fares remain unavailable.
