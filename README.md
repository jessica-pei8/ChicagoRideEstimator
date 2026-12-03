# Chicago Taxi vs. TNP Trip Analysis
![](website.png)
A reproducible project that cleans and analyzes Chicago taxi and Transportation
Network Provider (TNP) trip data, trains historical cost models, and provides a
Streamlit website for comparing estimated taxi and rideshare costs.

The project reads local CSV files; it does not download the large source datasets
automatically. Raw data and address-derived caches are excluded from GitHub.

## Project overview

**Analyzing Taxi and Rideshare Costs in Chicago**

This project aims to show a measurable comparison of Chicago taxi and rideshare/Transportation Network
Provider (TNP) trips. It examines how historical trip costs relate to distance,
duration, pickup time, weekday, and pickup/drop-off areas, then uses those
patterns to estimate taxi and TNP costs for a hypothetical trip. The Streamlit
website lets users enter addresses, view supported locations on a map, compare
the historical cost estimates, and ask the project-scoped chatbot about the
results and limitations. These are historical estimates, not live fares.

The pipeline currently uses a reproducible 1% sample. Current descriptive
statistics and model metrics are written to `reports/mode_summary.csv` and
`reports/model_metrics.csv`; sample results are not population totals.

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
reproducible **1% sample** (seed `42`) for analysis and modeling. The raw
files still need to be scanned to calculate coverage. In the current local
copies, taxi has 5.43 million rows from 2025-01 through 2026-11; TNP has 15.38
million rows from 2026-01 through 2026-10. There are no 2025 TNP trips in those
local files, so the taxi/TNP comparison is limited to their overlapping
2026 coverage. Exact coverage is recalculated from the files when the pipeline
runs.

### Dataset links

- [Transportation Network Providers Trips](https://data.cityofchicago.org/Transportation/Transportation-Network-Providers-Trips-2025-/6dvr-xwnh/about_data)
- [Taxi Trips](https://data.cityofchicago.org/Transportation/Taxi-Trips-2024-/ajtu-isnz/about_data)
- [How Chicago Protects Privacy in TNP and Taxi Open Data](https://data.cityofchicago.org/stories/s/82d7-i4i2)

The analysis filters trip start timestamps to 2025 onward even though the taxi
dataset page includes earlier years. The large TNP export used for this project
is split across two CSV files; both parts are required and are read together.

The City's [privacy explanation](https://data.cityofchicago.org/stories/s/82d7-i4i2)
describes important limits in these trip records. Times are rounded to
15-minute intervals, and precise passenger GPS points are not published. When
a Census Tract and 15-minute window contains two or fewer unique trips, the
location is generalized to the Community Area level to reduce re-identification
risk; the City reports that about one-third of Census Tract values are blank
for this reason. Other blank tract values may be missing or outside Chicago.
Fare values are rounded to $2.50 and tips to $1.00, limiting exact-dollar
analysis. The models do not use Census Tracts.

### End-to-end process

The project moves from large City of Chicago CSV exports to a reproducible
analysis sample, trained models, and a Streamlit comparison tool:

1. **Read and sample the source data.** The pipeline reads only the needed
   columns from each multi-gigabyte CSV in 200,000-row chunks. It includes trips
   starting on or after January 1, 2025 and takes a reproducible 1% sample
   from each in-scope chunk using seed `42`. Trip IDs are deduplicated. During
   the scan, the pipeline also records source date coverage and observed
   pickup/drop-off community-area IDs; it does not need to load all raw rows
   into memory at once.
2. **Standardize and clean trips.** Taxi and TNP fields are converted to a
   common structure: timestamps, duration in minutes, distance in miles,
   pickup/drop-off community-area IDs, fare, tip, and trip total. Rows with
   missing required values or unusable area IDs are removed, as are trips with
   nonpositive duration, distance, or fare, trips longer than four hours, and
   trips traveling over 80 mph. TNP records are also limited to trips with at
   least 80% of both time and distance in Chicago. Shared or pooled TNP trips
   remain in descriptive summaries but are left out of cost-model training.
   Both endpoints must have valid Chicago community-area IDs (1–77). No narrow
   downtown coordinate box is applied, so the pipeline can use citywide trips
   when present. However, a full scan of the current local trip files found
   only 11 distinct area IDs. The cost models use pickup and drop-off area IDs
   as location features.
3. **Define the cost and analyze patterns.** The prediction target is the
   recorded trip total minus the reported taxi `Tips` or TNP `Tip`. Tips are
   discretionary and vary by rider, so excluding them makes trip costs more
   consistent to compare; recorded charges other than tips remain in the
   target. The pipeline derives time features (hour, weekday, and month) and
   cost per mile/minute,
   then creates summary tables and figures by month, pickup time, weekday,
   community area, and route. These descriptive results show associations in
   the sample, not causes or full-population counts.
4. **Train and evaluate separate models.** Taxi and TNP models are trained
   separately on non-shared trips. The pipeline compares a linear-regression
   baseline using distance and duration with a gradient-boosting model that
   can also use hour, weekday, month, and pickup/drop-off area. Trips are
   ordered by start time and divided chronologically: the earliest 60% trains
   the models, the next 20% selects the model and calibrates the estimate range,
   and the latest 20% is held out for testing. The model with the lower
   validation mean absolute error is selected for each mode; test metrics
   include MAE, RMSE, and MAPE. The displayed low/high range is based on the
   validation residuals and is not a guarantee.
5. **Turn addresses into an estimate.** On submission, the website sends
   uncached pickup/drop-off addresses to Nominatim for geocoding. It assigns
   coordinates by point-in-polygon against the 77 official Chicago community
   areas and rejects points outside those boundaries. Estimates are available
   only when the model training split contains trips for both endpoint areas.
   Public OSRM
   uses those coordinates to estimate driving distance and duration. The app
   passes the route, trip date/time, and assigned areas to the saved taxi and
   TNP estimators; each model uses its selected input features. It displays the
   estimates and empirical ranges. This is a historical comparison, not a live
   fare or traffic quote.
6. **Explore results and ask project questions.** The website's
   **Visualizations** tab displays the charts generated by the analysis
   pipeline. The chatbot uses Google Gemini to answer questions in natural
   language, grounded in the README, analysis report, model card, and data notes.
   It also accepts a trip request such as
   `Compare from 233 S Wacker Dr, Chicago to 100 W Randolph St, Chicago`. Add
   `on YYYY-MM-DD HH:MM` to specify a time; otherwise the current local date/time
   is used. Those structured trip requests go through the project's cost models,
   not Gemini.
   Public-transit estimates are not shown because the project does not have a
   verified OTP/GTFS router and current fare source.

## Project layout

```text
app/
  web.py                        Streamlit app tabs and visualization gallery
  estimator.py                  Address-based cost-estimator interface
data/
  Boundaries.csv                Official Chicago community-area polygons
  .gitkeep                      Large local trip CSVs are not committed
docs/
  data_notes.md                 Input schema, cleaning, and data caveats
models/                          Generated model and model cards
notebooks/
  Final_Chicago_Trip_Analysis.ipynb
  milestones/                    Original milestone notebooks
reports/                         Generated analysis tables, figures, and report
src/
  final_project.py               Data pipeline, analysis, and model training
  gemini_chat.py                  Gemini-backed project question answering
  geo.py                         Geocoding, polygon matching, and OSRM routing
tests/
requirements.txt                 Pinned Python dependencies
```

## Recreate the project

### Run the existing website

If `models/cost_models.joblib` and `data/Boundaries.csv` are already present,
you can start the website without rerunning the data pipeline. From the project
root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:GEMINI_API_KEY = "your Google AI Studio API key"
$env:NOMINATIM_USER_AGENT = "ChicagoTripEstimator/1.0 (your contact information)"
python -m streamlit run app\web.py
```

Create a Gemini API key in
[Google AI Studio](https://aistudio.google.com/apikey). The chat defaults to
`gemini-3.8-flash`; set `GEMINI_MODEL` to use another model available to your
API project. The default model currently has a free tier, subject to Google's
quota and availability. Keep the key in the shell environment, not in source
files or commits.

Open the local URL printed by Streamlit, usually
[`http://localhost:8501`](http://localhost:8501). The user-agent setting is
required for address geocoding and routing. The app displays a notice that
submitting an address comparison sends uncached addresses to Nominatim and
coordinates to public OSRM; there is no separate consent checkbox. Press
`Ctrl+C` in the terminal to stop the website.

If `.venv` or the generated model is missing, follow the setup and pipeline
steps below first. Model generation requires all three raw trip CSVs and the
community-area boundary file.

### 1. Install Python dependencies

Python 3.12 or newer is required by the pinned NumPy dependency. From the
project root, create and activate a virtual environment in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you use a different Python version that is 3.12 or newer, replace `-3.12`
with that version (for example, `-3.13`).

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
data/Boundaries.csv
```

The TNP dataset is very large, so it is provided in two CSV files.
`TNP_Trips_pt2.csv` contains the continuation of `TNP_Trips.csv`; both
files are required, and the pipeline reads them together as the TNP trip data.
Download the City of Chicago
[Community Areas boundary dataset](https://data.cityofchicago.org/Facilities-Geographic-Boundaries/Boundaries-Community-Areas/igwz-8jzy)
as `Boundaries.csv`; it supplies the official polygons used to match addresses.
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

The pipeline scans the trip CSVs in chunks and takes a deterministic 1% sample
(seed `42`) to keep model training manageable. It creates processed data,
area-coverage reports, figures, and model files. Processing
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

Set a Gemini API key and a contact-bearing user agent for Nominatim, then start
Streamlit:

```powershell
$env:GEMINI_API_KEY = "your Google AI Studio API key"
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

The chatbot uses Google Gemini (`gemini-3.8-flash` by default) for natural
language answers about the project. It is given the project README, generated
analysis report, model card, and data notes as context, along with recent
project-chat turns. Structured address-estimate requests are handled by the
existing estimator instead of being sent to Gemini. Other chat messages and
project context are sent to Google's API; Gemini's free tier may use prompts to
improve Google's products. The integration requests stateless interactions, but
users should still avoid entering sensitive information. See Google's
[Gemini API pricing and free-tier terms](https://ai.google.dev/gemini-api/docs/pricing).

The chatbot also accepts address comparisons in this format:

```text
Compare from 233 S Wacker Dr, Chicago to 100 W Randolph St, Chicago
```

Optionally add `on YYYY-MM-DD HH:MM` to use a requested trip date and time.
Without that suffix, the current local date/time is used. Chat-based address
requests use the same Nominatim, Chicago polygon matching, OSRM routing, and
cost models as the trip form; uncached addresses and route coordinates are sent
to those public services as described above.

The website has a **Trip estimator** tab and a **Visualizations** tab. The
visualization gallery displays available PNG charts from `reports/figures`;
rerun the analysis pipeline to regenerate them.

## Outputs

- `data/processed/trips.parquet`: cleaned deterministic trip sample.
- `reports/area_coverage.csv`: pickup/drop-off area representation in each
  model's chronological training split.
- `models/cost_models.joblib`: fitted taxi and TNP cost models.
- `models/model_card.md` and `models/model_card.json`: model details and metrics.
- `reports/`: generated data-quality summaries, analysis tables, figures, and
  `final_report.md`. The longer final-project write-up is
  `final_project_report.md`.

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
   for geocoding, then matches each coordinate to one of the official
   community-area polygons in `data/Boundaries.csv`. Points outside Chicago
   are rejected. The polygon match identifies the area but does not itself
   provide a cost estimate.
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

- The pipeline accepts citywide trips with valid community-area IDs.
  `reports/area_coverage.csv` shows which of the 77 areas have training
  examples by mode and endpoint. The app rejects estimates when either
  endpoint lacks training support, even though its boundary polygon is known.
  The current local trip files contain only 11 distinct IDs, so training
  coverage remains limited until broader source exports are supplied.
- Source locations and times are privacy-aggregated: times are rounded to
  15-minute intervals, and sparse Census Tract/time groups are generalized to
  the Community Area level. Some Census Tract values are therefore blank.
  Fares are rounded to $2.50 and tips to $1.00, limiting precision.
- Address matching uses official community-area polygons rather than an
  observed-centroid approximation. Addresses exactly on a shared polygon border
  are rejected as ambiguous.
- Nominatim and OSRM are public services, not guaranteed free-tier APIs. Follow
  their current usage policies. Submitting a trip sends uncached addresses to
  Nominatim and coordinates to OSRM; the app does not prompt for consent. OSRM
  route duration does not account for live traffic.
- No verified transit router, GTFS network, or current fare source is configured.
  Transit itinerary and fare estimates are therefore unavailable.
