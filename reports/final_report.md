# Final project: Chicago taxi vs TNP

All figures and metrics below are generated from the local trip CSVs by `src/final_project.py`.
The analysis uses a deterministic chunk-stratified 0.50% sample.
Rows are reported as sampled counts and must not be interpreted as population totals.
The cleaned sample covers 2025-01-01 through 2026-10-31; this is a partial-period view, not a year-over-year comparison.

## Local source coverage

- Taxi: 5,429,389 rows in the local files, timestamps range 2025-01-01 00:00:00 to 2026-11-01 00:00:00.
- TNP: 15,379,149 rows in the local files, timestamps range 2026-01-01 00:00:00 to 2026-10-31 23:45:00.

Centroid analysis found 93 observed coordinate pairs across 11 area IDs. Address assignment uses a 2 km nearest-centroid limit and is approximate.

## Mode summary

mode  trips  median_fare_plus_mandatory_charges  mean_fare_plus_mandatory_charges  median_total_including_tips  mean_total_including_tips  median_distance_mi  median_duration_min  median_cost_per_mile  mean_cost_per_mile  median_cost_per_minute  mean_cost_per_minute
taxi  25213                                 9.0                              9.96                        10.75                      11.49                1.36                 9.13                  6.46               21.98                    0.98                  2.48
 tnp  75634                               15.34                             16.83                        16.32                      17.99                 1.8                10.23                  8.56               10.38                    1.53                  1.76

## Findings

- Taxi has 25,213 cleaned sample trips; median fare plus mandatory charges are $9.00 (mean $9.96). Median trip distance is 1.36 mi and median duration is 9.1 min.
- TNP has 75,634 cleaned sample trips; median fare plus mandatory charges are $15.34 (mean $16.83). Median trip distance is 1.80 mi and median duration is 10.2 min.
- Taxi estimates use gradient boosting; the model was selected by lower chronological validation MAE. The nonlinear candidate's top associated inputs are distance_mi, duration_min, hour.
- TNP estimates use linear baseline; the model was selected by lower chronological validation MAE. The nonlinear candidate's top associated inputs are duration_min, distance_mi, hour.
- Test distance bands use short (0-3 mi), medium (3-10 mi), and long (10+ mi); sparse bands must not be interpreted as stable results.
- Monthly trip volume is shown as a reproducible sample; mode share is only plotted during overlapping source coverage from 2026-01, because the local TNP files have no 2025 records.
- The model feature-importance table reports predictive association, not causal effects.

## Figure findings

- Taxi has sampled trips in 22 months; its largest sample month is 2026-06 (1,431 trips). These are sample counts, not full-system volumes.
- TNP has sampled trips in 10 months; its largest sample month is 2026-03 (8,057 trips). These are sample counts, not full-system volumes.
- Taxi median cost per mile ranges from $5.67/mi at hour 6 (n=430) to $6.97/mi at hour 17 (n=2,032) in this sample.
- TNP median cost per mile ranges from $6.21/mi at hour 5 (n=426) to $9.97/mi at hour 17 (n=5,224) in this sample.
- The busiest sampled community-area pair is 8 to 8 (tnp, n=10,627, median observed cost $12.92); sparse routes are not reliable zone-price estimates.

## Held-out model metrics

mode                                model  selected_for_estimates  validation_mae_dollars  train_rows  validation_rows  test_rows          test_start            test_end  mae_dollars  rmse_dollars  mape  interval_coverage_10_90
taxi                      linear baseline                   False                   1.757       14910             5228       5075 2026-06-26 23:15:00 2026-10-31 23:45:00        1.931         4.831 0.143                    0.766
taxi                    gradient boosting                    True                   1.729       14910             5228       5075 2026-06-26 23:15:00 2026-10-31 23:45:00        1.951         4.341 0.158                    0.741
taxi   gradient boosting | short (0-3 mi)                    True                   1.729       14910             5228       4591 2026-06-26 23:15:00 2026-10-31 23:45:00        1.852         4.312 0.158                    0.765
taxi gradient boosting | medium (3-10 mi)                    True                   1.729       14910             5228        478 2026-06-26 23:30:00 2026-10-31 15:30:00        2.758         4.222 0.148                    0.515
taxi    gradient boosting | long (10+ mi)                    True                   1.729       14910             5228          6 2026-06-29 12:15:00 2026-09-11 18:30:00       13.886        17.111 0.263                    0.167
 tnp                      linear baseline                    True                   3.888       45140            15127      14722 2026-09-01 10:15:00 2026-10-31 23:45:00        4.095         6.204 0.219                    0.798
 tnp                    gradient boosting                   False                   4.029       45140            15127      14722 2026-09-01 10:15:00 2026-10-31 23:45:00        4.148         5.788 0.249                    0.790
 tnp     linear baseline | short (0-3 mi)                    True                   3.888       45140            15127      11737 2026-09-01 10:15:00 2026-10-31 23:45:00        3.808         5.698 0.219                    0.826
 tnp   linear baseline | medium (3-10 mi)                    True                   3.888       45140            15127       2971 2026-09-01 10:30:00 2026-10-31 23:45:00        5.207         7.854 0.215                    0.688
 tnp      linear baseline | long (10+ mi)                    True                   3.888       45140            15127         14 2026-09-03 14:30:00 2026-10-26 16:30:00        9.218        12.968 0.179                    0.429

## Limits

- 2026 is incomplete; the time series describes the observed period, not year-over-year change.
- The target is fare plus listed mandatory charges; tips are excluded. Observed total including tips is secondary.
- Source data has community-area IDs but no official boundaries; the website's address matching uses a nearest-observed-centroid approximation.
- The website estimates road distance and duration through public OSRM after consent; route duration is not live traffic.
- Historical estimates are not live fare quotes; surge/pricing changes may not be represented.
- No verified OTP instance, GTFS bundle, or current fare source is configured, so transit results are not fabricated.