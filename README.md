# Chicago Taxi vs. TNP Trip Analysis

A reproducible project that cleans and analyzes Chicago taxi and Transportation
Network Provider (TNP) trip data, trains historical cost models, and provides a
Streamlit website for comparing estimated taxi and rideshare costs.

The project reads local CSV files; it does not download the large source datasets
automatically. Raw data and address-derived caches are excluded from GitHub.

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

`TNP_Trips_pt2.csv` is the continuation of the TNP data. Keep the CSV headers
intact. The pipeline checks for the columns it uses; see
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

The modeled target is fare plus mandatory charges; discretionary tips are
excluded. These are historical estimates, not live quotes or surge-price
predictions.

## Pickup zones and how estimates work

In this project, a “zone” is a numbered Chicago community area from the trip
records. It is not a ZIP code, transit station, or custom radius. In
`reports/busiest_routes.csv`, for example, pickup zone `8` and drop-off zone
`32` identify the origin and destination community areas for that row.
`sample_size` is the number of matching cleaned trips in the project sample;
`median_cost` is their historical median fare plus mandatory charges.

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
   target is fare plus mandatory charges; tips are excluded.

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
