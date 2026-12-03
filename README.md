# Chicago Taxi vs. TNP Trip Analysis

A reproducible project that cleans and analyzes Chicago taxi and Transportation
Network Provider (TNP) trip data, trains historical cost models, and provides a
Streamlit website for comparing estimated taxi and rideshare costs.

The project reads local CSV files; it does not download the large source datasets
automatically. Raw data and address-derived caches are excluded from GitHub.

## Project overview

**Analyzing Taxi and Rideshare Costs in Chicago**

This projects aim to show a measurable comparison of Chicago taxi and rideshare/Transportation Network
Provider (TNP) trips. I examine how historical trip costs relate to distance,
duration, pickup time, weekday, and pickup/drop-off areas, then use those
patterns to estimate taxi and TNP costs for a hypothetical trip. The Streamlit
website lets users enter addresses, view supported locations on a map, compare
the historical cost estimates, and ask the project-scoped chatbot about the
results and limitations. These are historical estimates, not live fares.

The cleaned 0.5% sample currently has median pre-tip trip totals of
**$9.30 for taxi** and **$15.34 for TNP**. The local taxi records cover
2025-01 through 2026-11, while the local TNP records cover 2026-01 through
2026-10. Because those periods do not fully overlap, the figures should not be
read as a same-period comparison, and the sample medians are not population
totals.

### Research challenge

Travelers can choose between taxis and rideshare/TNP services, but expected
costs vary with trip length, duration, time, and location. The project
investigates whether recent historical trip records can describe these cost
patterns and support a useful estimate for a future trip. Public-transit
itinerary and fare comparison is outside the working prototype because it does
not yet have a verified transit router, GTFS feeds, and current fare source.

### Research questions

1. How do taxi and TNP trip volumes and observed costs compare over the period
   where both local datasets are available?
2. How do trip distance, duration, pickup hour, weekday, and pickup/drop-off
   community areas relate to the recorded pre-tip trip total?
3. Which model best predicts historical taxi and TNP costs on later, held-out
   trips, and how accurate are those predictions?

### Dataset importance and scope

The City of Chicago trip records provide real-world trip distances, durations,
timestamps, community-area IDs, and fare-related fields. This makes it possible
to compare usage and costs across taxi and TNP trips and train models against
observed outcomes rather than invented sample prices.

The source exports are multi-gigabyte files containing millions of records.
For a manageable recent-period analysis, the pipeline includes trips starting
on or after **January 1, 2025**, reads the CSVs in chunks, and takes a
reproducible **0.5% sample** (seed `42`) for analysis and modeling. The raw
files still need to be scanned to calculate coverage. In the current local
copies, taxi has 5.43 million rows from 2025-01 through 2026-11; TNP has 15.38
million rows from 2026-01 through 2026-10. There are no 2025 TNP trips in those
local files, so the taxi/TNP comparison is limited to their overlapping
2026 coverage. Exact coverage is recalculated from the files when the pipeline
runs.

### Dataset links

- [Transportation Network Providers Trips — 2025 to present](https://data.cityofchicago.org/Transportation/Transportation-Network-Providers-Trips-2025-/6dvr-xwnh/about_data)
- [Taxi Trips — dataset page](https://data.cityofchicago.org/Transportation/Taxi-Trips-2024-/ajtu-isnz/about_data)

The analysis filters trip start timestamps to 2025 onward even though the taxi
dataset page includes earlier years. The large TNP export used for this project
is split across two CSV files; both parts are required and are read together.

### Overview of methodology

1. **Prepare the data:** read the large CSVs in chunks, select the fields used
   by the project, take the fixed-seed sample, standardize fare and time
   fields, and remove invalid or out-of-scope records. Shared and pooled TNP
   trips remain available for descriptive summaries but are excluded from
   model training.
2. **Explore patterns:** compare trip counts, median costs, cost per mile and
   minute, and patterns by month, pickup hour, weekday, community area, and
   route. Visualizations are generated from the cleaned sample.
3. **Train and evaluate:** model the recorded trip total before tips, calculated
   as `Trip Total` minus the reported `Tips`/`Tip` value.
   Compare a linear distance/duration baseline with a gradient-boosting
   candidate using chronological training, validation, and test periods; pick
   the model with lower validation mean absolute error.
4. **Estimate a trip:** the website geocodes submitted addresses and
   approximates their community areas using the nearest observed centroid.
   Public OSRM supplies estimated road distance and duration. The app passes
   these values and the requested trip time to the taxi and TNP estimators.
   Location matching is approximate, and OSRM duration is not live traffic.

## Project layout

```text
app/
  web.py                        Streamlit app tabs and visualization gallery
  estimator.py                  Address-based cost-estimator interface
data/
  .gitkeep                      Local source data goes here; CSVs are not committed
docs/
  data_notes.md                 Input schema, cleaning, and data caveats
models/                          Generated model and model cards
notebooks/
  Final_Chicago_Trip_Analysis.ipynb
  milestones/                    Original milestone notebooks
reports/                         Generated analysis tables, figures, and report
src/
  final_project.py               Data pipeline, analysis, and model training
  geo.py                         Geocoding, location checks, and OSRM routing
tests/
requirements.txt                 Pinned Python dependencies
```

## Recreate the project

### 1. Install Python dependencies

Python 3.10 or newer is recommended. From the project root, create and activate a
virtual environment in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Get the source trip data

Download the taxi and TNP trip CSV exports from the
[City of Chicago Data Portal](https://data.cityofchicago.org/). Place them
directly in the `data` folder with these exact names:

```text
data/Taxi_Trips.csv
data/TNP_Trips.csv
data/TNP_Trips_pt2.csv
```

The TNP dataset is very large, so it is provided in two CSV files.
`TNP_Trips_pt2.csv` contains the continuation of `TNP_Trips.csv`; both
files are required, and the pipeline reads them together as the TNP trip data.
Keep the CSV headers intact. The pipeline checks for the columns it uses; see
[`docs/data_notes.md`](./docs/data_notes.md) for the required fields and
limitations. Portal datasets and exports can change, so confirm that the files
you download have the expected schema and coverage.

These source files are very large and are intentionally not included in this
repository. Other CSVs in your local `data` folder, such as permit datasets, are
not used by this project.

### 3. Run the analysis and train the models

```powershell
python src\final_project.py
```

The pipeline scans the CSVs in chunks and takes a deterministic 0.5% sample
(seed `42`) to keep model training manageable. It creates processed data,
community-area centroid lookups, reports, figures, and model files. Processing
the multi-gigabyte source files can take a while.

To use a different sample fraction:

```powershell
python src\final_project.py --sample-fraction 0.01
```

### 4. Run the tests

```powershell
python -m unittest discover -s tests -v
```

### 5. Start the website

Set a contact-bearing user agent for Nominatim, then start Streamlit:

```powershell
$env:NOMINATIM_USER_AGENT = "ChicagoTripEstimator/1.0 (your contact information)"
python -m streamlit run app\web.py
```

Open the local URL printed by Streamlit, usually
[`http://localhost:8501`](http://localhost:8501). Enter pickup and drop-off
addresses and submit the comparison. On submission, uncached addresses are sent
to Nominatim for geocoding, and the resulting coordinates are sent to public
OSRM for an estimated road distance and duration. The app does not show consent
checkboxes; do not enter addresses unless you are comfortable with this data
sharing. Route duration is not live traffic. Press `Ctrl+C` in the terminal to
stop the server.

The chatbot uses fixed, project-specific responses and declines unrelated
questions; it is not a general-purpose assistant.

The website has a **Trip estimator** tab and a **Visualizations** tab. The
visualization gallery displays available PNG charts from `reports/figures`;
rerun the analysis pipeline to regenerate them.

## Outputs

- `data/processed/trips.parquet`: cleaned deterministic trip sample.
- `data/processed/community_area_centroids.csv`: observed location points by
  community area.
- `models/cost_models.joblib`: fitted taxi and TNP cost models.
- `models/model_card.md` and `models/model_card.json`: model details and metrics.
- `reports/`: generated data-quality summaries, analysis tables, figures, and
  `final_report.md`.

The modeled target is the recorded trip total before tips, calculated as
`Trip Total` minus the reported tip column (`Tips` for taxi and `Tip` for TNP).
Tips are excluded because they are discretionary and vary by rider; using the
pre-tip total makes trip costs more consistent to compare. The target still
includes recorded charges other than tips. These are historical estimates, not
live quotes or surge-price predictions.

## Pickup zones and how estimates work

In this project, a “zone” is a numbered Chicago community area from the trip
records. It is not a ZIP code, transit station, or custom radius. In
`reports/busiest_routes.csv`, for example, pickup zone `8` and drop-off zone
`32` identify the origin and destination community areas for that row.
`sample_size` is the number of matching cleaned trips in the project sample;
`median_cost` is their historical median recorded trip total before tips.

For a website estimate:

1. When the user submits a trip, the app sends uncached addresses to Nominatim
   for geocoding. It checks its supported map rectangle and assigns each
   location to the nearest observed community-area centroid, rejecting matches
   over 2 km away. This is approximate because the local data contains only 11
   area IDs and 93 observed coordinate pairs.
2. The app sends the resulting coordinates to public OSRM, which supplies
   estimated road miles and driving duration. This duration is not live traffic.
3. The app supplies the route distance, duration, trip date/time, and assigned
   community-area IDs to separate taxi and TNP historical cost estimators. The
   target is the recorded `Trip Total` minus reported tips.

The pipeline compares a linear distance/duration baseline with a gradient
boosting model and selects by chronological validation mean absolute error
(MAE). In the current saved models, taxi uses gradient boosting, while TNP uses
the linear baseline. Therefore, the current taxi estimate uses distance,
duration, hour, weekday, month, pickup area, and drop-off area; the TNP baseline
uses only distance and duration. The displayed low/high range adds the
10th/90th percentile validation residuals to the point estimate. It is an
empirical range, not a guarantee or a live quote.

## Location, routing, and transit limitations

- The local trip data represents only 11 community-area IDs and 93 observed
  coordinate pairs. The website's map rectangle is derived from these points,
  not official Chicago boundaries. Addresses outside it are rejected.
- Address matching chooses the nearest observed point and rejects a match more
  than 2 km away. It is approximate and can be wrong near area borders.
- Nominatim and OSRM are public services, not guaranteed free-tier APIs. Follow
  their current usage policies. Submitting a trip sends uncached addresses to
  Nominatim and coordinates to OSRM; the app does not prompt for consent. OSRM
  route duration does not account for live traffic.
- No verified transit router, GTFS network, or current fare source is configured.
  Transit itinerary and fare estimates are therefore unavailable.
