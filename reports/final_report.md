# Final project: Chicago taxi vs TNP

All figures and metrics below are generated from the local trip CSVs by `src/final_project.py`.
The analysis uses a deterministic chunk-stratified 1.00% sample.
Rows are reported as sampled counts and must not be interpreted as population totals.
The cleaned sample covers 2025-01-01 through 2026-11-01; this is a partial-period view, not a year-over-year comparison.

## Local source coverage

- Taxi: 5,429,389 rows in the local files, timestamps range 2025-01-01 00:00:00 to 2026-11-01 00:00:00.
- TNP: 15,379,149 rows in the local files, timestamps range 2026-01-01 00:00:00 to 2026-10-31 23:45:00.

The website matches addresses to official Chicago community-area polygons. The model only estimates areas represented in its chronological training split: taxi: 9/77 pickup and 10/77 drop-off areas; tnp: 11/77 pickup and 11/77 drop-off areas.

## Mode summary

mode  trips  median_pre_tip_total  mean_pre_tip_total  median_total_including_tips  mean_total_including_tips  median_distance_mi  median_duration_min  median_cost_per_mile  mean_cost_per_mile  median_cost_per_minute  mean_cost_per_minute
taxi  50407                  9.29               10.29                        10.75                      11.44                1.36                 9.12                  6.72               20.85                    1.02                  2.45
 tnp 151307                 15.35               16.84                        16.33                      18.01                 1.8                10.23                  8.56               10.38                    1.53                  1.76

## Findings

- Taxi has 50,407 cleaned sample trips; median pre-tip total is $9.29 (mean $10.29). Median trip distance is 1.36 mi and median duration is 9.1 min.
- TNP has 151,307 cleaned sample trips; median pre-tip total is $15.35 (mean $16.84). Median trip distance is 1.80 mi and median duration is 10.2 min.
- Taxi estimates use gradient boosting; the model was selected by lower chronological validation MAE. The nonlinear candidate's top associated inputs are distance_mi, duration_min, hour.
- TNP estimates use linear baseline; the model was selected by lower chronological validation MAE. The nonlinear candidate's top associated inputs are duration_min, hour, distance_mi.
- Test distance bands use short (0-3 mi), medium (3-10 mi), and long (10+ mi); sparse bands must not be interpreted as stable results.
- Monthly trip volume is shown as a reproducible sample; mode share is only plotted during overlapping source coverage from 2026-01, because the local TNP files have no 2025 records.
- The model feature-importance table reports predictive association, not causal effects.

## Figure findings

- Taxi has sampled trips in 23 months; its largest sample month is 2026-06 (2,882 trips). These are sample counts, not full-system volumes.
- TNP has sampled trips in 10 months; its largest sample month is 2026-03 (16,087 trips). These are sample counts, not full-system volumes.
- Taxi median cost per mile ranges from $6.07/mi at hour 6 (n=854) to $7.23/mi at hour 17 (n=4,042) in this sample.
- TNP median cost per mile ranges from $6.24/mi at hour 5 (n=865) to $10.05/mi at hour 17 (n=10,433) in this sample.
- The busiest sampled community-area pair is 8 to 8 (tnp, n=21,162, median observed cost $12.95); sparse routes are not reliable zone-price estimates.

## Held-out model metrics

mode                                model  selected_for_estimates  validation_mae_dollars  train_rows  validation_rows  test_rows          test_start            test_end  mae_dollars  rmse_dollars  mape  interval_coverage_10_90
taxi                      linear baseline                   False                   1.756       29564            10606      10237 2026-06-26 10:45:00 2026-11-01 00:00:00        1.889         4.454 0.140                    0.771
taxi                    gradient boosting                    True                   1.721       29564            10606      10237 2026-06-26 10:45:00 2026-11-01 00:00:00        1.909         4.061 0.153                    0.753
taxi   gradient boosting | short (0-3 mi)                    True                   1.721       29564            10606       9233 2026-06-26 10:45:00 2026-11-01 00:00:00        1.822         4.055 0.154                    0.775
taxi gradient boosting | medium (3-10 mi)                    True                   1.721       29564            10606        996 2026-06-26 13:15:00 2026-11-01 00:00:00        2.622         3.842 0.138                    0.551
taxi    gradient boosting | long (10+ mi)                    True                   1.721       29564            10606          8 2026-06-29 03:00:00 2026-09-11 18:30:00       13.732        16.805 0.261                    0.125
 tnp                      linear baseline                    True                   3.896       90235            30262      29550 2026-09-01 07:45:00 2026-10-31 23:45:00        4.119         6.259 0.220                    0.793
 tnp                    gradient boosting                   False                   3.933       90235            30262      29550 2026-09-01 07:45:00 2026-10-31 23:45:00        4.085         5.827 0.239                    0.789
 tnp     linear baseline | short (0-3 mi)                    True                   3.896       90235            30262      23488 2026-09-01 07:45:00 2026-10-31 23:45:00        3.839         5.733 0.221                    0.821
 tnp   linear baseline | medium (3-10 mi)                    True                   3.896       90235            30262       6032 2026-09-01 07:45:00 2026-10-31 23:45:00        5.193         7.957 0.216                    0.685
 tnp      linear baseline | long (10+ mi)                    True                   3.896       90235            30262         30 2026-09-03 14:30:00 2026-10-30 21:15:00        7.538        11.241 0.158                    0.567

## Limits

- 2026 is incomplete; the time series describes the observed period, not year-over-year change.
- The target is Trip Total minus reported tips (the pre-tip total). Tips are excluded because they are discretionary and vary by rider, making trip costs more consistent to compare.
- Address matching uses the supplied official community-area boundaries. Estimates are limited to areas with training records; see `area_coverage.csv`.
- The website estimates road distance and duration through public OSRM when a trip is submitted; route duration is not live traffic.
- Historical estimates are not live fare quotes; surge/pricing changes may not be represented.
- No verified OTP instance, GTFS bundle, or current fare source is configured, so transit results are not fabricated.