# Cost model card

- Target: fare plus listed mandatory charges; discretionary tips excluded.
- Models: separate taxi and non-shared TNP estimators; linear distance/duration baseline and HistGradientBoostingRegressor candidate. The selected estimator is chosen by validation MAE.
- Input features: distance, duration, start hour, day of week, month, pickup community area, and drop-off community area.
- Split: earliest 60% of rows for training, next 20% for residual calibration, latest 20% for final chronological test.
- Interval: additive 10th/90th percentile residuals measured on the calibration period.
- Scope: deterministic sample from the local source files; exact dates and metrics are listed below.

## Chronological periods and selected models

- Taxi: train 2025-01-01 00:45:00 to 2026-02-28 04:30:00; calibrate 2026-02-28 05:45:00 to 2026-06-26 22:30:00; test 2026-06-26 23:15:00 to 2026-10-31 23:45:00; selected `gradient boosting` by validation MAE.
- TNP: train 2026-01-01 00:00:00 to 2026-07-02 22:00:00; calibrate 2026-07-02 22:15:00 to 2026-09-01 10:00:00; test 2026-09-01 10:15:00 to 2026-10-31 23:45:00; selected `linear baseline` by validation MAE.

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

## Known limits

- Estimates are historical and are not live fare quotes.
- Address matching is a separate approximate web-app step; the cost model itself uses community-area IDs.
- Public OSRM provides estimated road distance and duration, not live traffic.
- HistGradientBoosting feature associations do not establish causal price effects.
- Interval coverage is empirical and may drift as fare policies or market conditions change.