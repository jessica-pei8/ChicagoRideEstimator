# Cost model card

- Target: Trip Total minus reported tips (the pre-tip total).
- Tip treatment: reported tips are excluded because they are discretionary and vary by rider.
- Models: separate taxi and non-shared TNP estimators; linear distance/duration baseline and HistGradientBoostingRegressor candidate. The selected estimator is chosen by validation MAE.
- Input features: distance, duration, start hour, day of week, month, pickup community area, and drop-off community area.
- Split: earliest 60% of rows for training, next 20% for residual calibration, latest 20% for final chronological test.
- Interval: additive 10th/90th percentile residuals measured on the calibration period.
- Scope: deterministic sample from the local source files; exact dates and metrics are listed below.

## Chronological periods and selected models

- Taxi: train 2025-01-01 00:45:00 to 2026-02-25 14:30:00; calibrate 2026-02-25 14:45:00 to 2026-06-26 10:30:00; test 2026-06-26 10:45:00 to 2026-11-01 00:00:00; selected `gradient boosting` by validation MAE.
- TNP: train 2026-01-01 00:00:00 to 2026-07-02 19:00:00; calibrate 2026-07-02 19:15:00 to 2026-09-01 07:30:00; test 2026-09-01 07:45:00 to 2026-10-31 23:45:00; selected `linear baseline` by validation MAE.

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

## Known limits

- Estimates are historical and are not live fare quotes.
- Training-set area coverage by mode and endpoint (details in `reports/area_coverage.csv`): taxi: 9/77 pickup and 10/77 drop-off areas; tnp: 11/77 pickup and 11/77 drop-off areas.
- Official polygons map coordinates to community areas but do not add trip training data for areas absent from the source records.
- Public OSRM provides estimated road distance and duration, not live traffic.
- HistGradientBoosting feature associations do not establish causal price effects.
- Interval coverage is empirical and may drift as fare policies or market conditions change.