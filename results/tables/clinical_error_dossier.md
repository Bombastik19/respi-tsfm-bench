# Clinical Error Analysis Dossier (Top 5 Distinct Misses, `h=1..4`)

## US — `admissions`

### `timesfm_3p0` (`env_holiday_ed`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | ED Δ% | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---:|---|---|---|
| NY | 2025-12-20 | 2026-01-17 | 4 | `post_peak_decline` | 1233 | 6471 [3465, 10785] | 4348.5 | over_pred | MLK Day | -6.54 | 8.95 (-0.99) | 1.76 (-1.2) | `holiday_reporting_distortion | post_peak_overshoot | ed_surge_shift` |
| NY | 2025-12-27 | 2026-01-24 | 4 | `post_peak_decline` | 692 | 4743 [2610, 7953] | 3435.2 | over_pred | MLK Day | -8.1 | 12.13 (-0.29) | -4.81 (-1.92) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | ed_surge_shift` |
| PA | 2025-01-11 | 2025-02-08 | 4 | `peak_window` | 4357 | 1036 [653, 1789] | 3073.8 | under_pred | New Year's Eve; New Year's Day; New Year's Period | 4.73 | 10.54 (-0.32) | 1.28 (-1.36) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |
| NY | 2025-12-20 | 2026-01-10 | 3 | `peak_window` | 2387 | 5936 [3598, 9089] | 2856.4 | over_pred | New Year's Eve; New Year's Day; New Year's Period | -5.12 | 17.61 (0.91) | 2.16 (-1.16) | `holiday_reporting_distortion | peak_timing_or_magnitude_overshoot | ed_surge_shift` |
| PA | 2026-01-03 | 2026-01-31 | 4 | `post_peak_decline` | 1035 | 4430 [2442, 7542] | 2829.3 | over_pred | MLK Day | -4.26 | 11.63 (-0.07) | -10.62 (-2.69) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | ed_surge_shift` |

### `chronos_2` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | ED Δ% | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---:|---|---|---|
| PA | 2026-01-03 | 2026-01-31 | 4 | `post_peak_decline` | 1035 | 5531 [3053, 8193] | 3796.3 | over_pred | MLK Day | -4.26 | 11.63 (-0.07) | -10.62 (-2.69) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | ed_surge_shift` |
| PA | 2026-01-03 | 2026-01-24 | 3 | `post_peak_decline` | 1233 | 5334 [3213, 7541] | 3465.1 | over_pred | MLK Day | -3.64 | 11.62 (-0.07) | -4.14 (-1.97) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | ed_surge_shift` |
| NY | 2025-12-27 | 2026-01-24 | 4 | `post_peak_decline` | 692 | 4141 [2689, 5743] | 3042.1 | over_pred | MLK Day | -8.1 | 12.13 (-0.29) | -4.81 (-1.92) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | ed_surge_shift` |
| NY | 2025-12-20 | 2026-01-17 | 4 | `post_peak_decline` | 1233 | 4819 [2791, 7303] | 3030.2 | over_pred | MLK Day | -6.54 | 8.95 (-0.99) | 1.76 (-1.2) | `holiday_reporting_distortion | post_peak_overshoot | ed_surge_shift` |
| PA | 2025-01-11 | 2025-02-08 | 4 | `peak_window` | 4357 | 1106 [220, 2454] | 2826.7 | under_pred | New Year's Eve; New Year's Day; New Year's Period | 4.73 | 10.54 (-0.32) | 1.28 (-1.36) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |

### `lgbm_quantile` (`env_holiday_ed`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | ED Δ% | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---:|---|---|---|
| PA | 2025-01-18 | 2025-02-15 | 4 | `peak_window` | 4569 | 750 [360, 805] | 3820.6 | under_pred | Presidents' Day | 2.99 | 13.87 (0.46) | 0.31 (-1.47) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |
| PA | 2025-01-11 | 2025-02-08 | 4 | `peak_window` | 4357 | 557 [269, 637] | 3776.0 | under_pred | New Year's Eve; New Year's Day; New Year's Period | 4.73 | 10.54 (-0.32) | 1.28 (-1.36) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |
| CA | 2025-01-11 | 2025-02-01 | 3 | `peak_window` | 4599 | 843 [431, 1450] | 3568.4 | under_pred | MLK Day | 2.07 | 22.65 (0.65) | 10.12 (-1.75) | `holiday_reporting_distortion | surge_peak_undershoot | cold_snap_anomaly | ed_surge_shift` |
| TX | 2025-01-11 | 2025-02-01 | 3 | `peak_window` | 4729 | 1093 [649, 1629] | 3399.7 | under_pred | MLK Day | 6.98 | 12.65 (0.62) | 13.34 (-1.12) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |
| PA | 2025-01-11 | 2025-02-01 | 3 | `peak_window` | 3852 | 599 [292, 674] | 3236.5 | under_pred | MLK Day | 3.65 | 12.87 (0.22) | 1.57 (-1.33) | `holiday_reporting_distortion | surge_peak_undershoot | ed_surge_shift` |

## ARM — `sari`

### `timesfm_3p0` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2025-02-22 | 2025-03-01 | 1 | `peak_window` | 323 | 108 [83.6, 139] | 206 | under_pred | Women's Day | 0.056 (-0.056) | 18.0 | 1.0/0.0 (1.0/0.0) | 8.1 (-0.37) | -3.6 (-1.63) | `holiday_reporting_distortion | surge_peak_undershoot | cold_snap_anomaly` |
| ARM | 2025-11-22 | 2025-12-20 | 4 | `peak_window` | 285 | 107 [60.2, 188] | 152 | under_pred | — | 0.25 (0.083) | 28.0 | 7.0/0.0 (0.0/7.0) | 12.51 (0.76) | 0.36 (-1.24) | `surge_peak_undershoot` |
| ARM | 2025-03-08 | 2025-03-22 | 2 | `post_peak_decline` | 214 | 84.4 [56.7, 141] | 112 | under_pred | Women's Day | 0.0 (-0.147) | 26.0 | 0.0/0.0 (0.0/0.0) | 10.08 (0.14) | 8.48 (-0.43) | `holiday_reporting_distortion` |
| ARM | 2026-11-14 | 2026-11-21 | 1 | `peak_window` | 180 | 69.2 [54.5, 97.8] | 102 | under_pred | — | 0.0 (0.0) | 20.0 | 0.0/0.0 (0.0/0.0) | 8.06 (-0.38) | 8.33 (-0.44) | `surge_peak_undershoot` |
| ARM | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 205 | 86.9 [48.2, 149] | 99.1 | under_pred | — | 0.262 (0.262) | 42.0 | 11.0/0.0 (0.0/11.0) | 17.35 (2.01) | 4.2 (-0.85) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |

### `chronos_2` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2025-02-22 | 2025-03-01 | 1 | `peak_window` | 323 | 121 [84.6, 160] | 190 | under_pred | Women's Day | 0.056 (-0.056) | 18.0 | 1.0/0.0 (1.0/0.0) | 8.1 (-0.37) | -3.6 (-1.63) | `holiday_reporting_distortion | surge_peak_undershoot | cold_snap_anomaly` |
| ARM | 2025-11-29 | 2025-12-20 | 3 | `peak_window` | 285 | 115 [71.5, 174] | 152 | under_pred | — | 0.25 (0.15) | 28.0 | 7.0/0.0 (0.0/7.0) | 12.51 (0.76) | 0.36 (-1.24) | `surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2026-11-14 | 2026-11-21 | 1 | `peak_window` | 180 | 65.7 [49.8, 86.2] | 108 | under_pred | — | 0.0 (0.0) | 20.0 | 0.0/0.0 (0.0/0.0) | 8.06 (-0.38) | 8.33 (-0.44) | `surge_peak_undershoot` |
| ARM | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 205 | 92.8 [49.3, 155] | 93.2 | under_pred | — | 0.262 (0.262) | 42.0 | 11.0/0.0 (0.0/11.0) | 17.35 (2.01) | 4.2 (-0.85) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| ARM | 2025-12-20 | 2026-01-10 | 3 | `inter_epidemic_baseline` | 109 | 225 [122, 366] | 85 | over_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.2 (-0.05) | 10.0 | 2.0/0.0 (0.0/2.0) | 17.34 (2.01) | -4.42 (-1.71) | `holiday_reporting_distortion | pm25_inversion_anomaly | cold_snap_anomaly` |

### `lgbm_quantile` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2025-02-15 | 2025-03-01 | 2 | `peak_window` | 323 | 123 [89.9, 162] | 181 | under_pred | Women's Day | 0.056 (-0.078) | 18.0 | 1.0/0.0 (1.0/0.0) | 8.1 (-0.37) | -3.6 (-1.63) | `holiday_reporting_distortion | surge_peak_undershoot | cold_snap_anomaly` |
| ARM | 2025-11-22 | 2025-12-20 | 4 | `peak_window` | 285 | 112 [79.5, 143] | 169 | under_pred | — | 0.25 (0.083) | 28.0 | 7.0/0.0 (0.0/7.0) | 12.51 (0.76) | 0.36 (-1.24) | `surge_peak_undershoot` |
| ARM | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 205 | 94.1 [75.9, 124] | 99.9 | under_pred | — | 0.262 (0.262) | 42.0 | 11.0/0.0 (0.0/11.0) | 17.35 (2.01) | 4.2 (-0.85) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| ARM | 2025-02-22 | 2025-03-22 | 4 | `post_peak_decline` | 214 | 117 [80.9, 153] | 91.7 | under_pred | — | 0.0 (-0.111) | 26.0 | 0.0/0.0 (0.0/0.0) | 10.08 (0.14) | 8.48 (-0.43) | `structural_turning_point_miss` |
| ARM | 2026-10-24 | 2026-11-21 | 4 | `peak_window` | 180 | 88.1 [52.9, 121] | 82.1 | under_pred | — | 0.0 (0.0) | 20.0 | 0.0/0.0 (0.0/0.0) | 8.06 (-0.38) | 8.33 (-0.44) | `surge_peak_undershoot` |

## ARM — `ili`

### `timesfm_3p0` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2023-10-28 | 2023-11-18 | 3 | `peak_window` | 52 | 12.5 [0, 39] | 30.9 | under_pred | — | 0.014 (nan) | 73.0 | nan/1.0 (nan/nan) | 9.51 (-0.01) | 10.08 (-0.27) | `surge_peak_undershoot` |
| ARM | 2025-03-01 | 2025-03-29 | 4 | `post_peak_decline` | 37 | 5.21 [0.795, 21.4] | 26.5 | under_pred | Women's Day | 0.0 (-0.056) | 8.0 | 0.0/0.0 (0.0/0.0) | 10.46 (0.24) | 9.46 (-0.33) | `holiday_reporting_distortion` |
| ARM | 2023-12-23 | 2024-01-06 | 2 | `post_peak_decline` | 10 | 42 [22.3, 63] | 25.6 | over_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.333 (0.29) | 39.0 | 13.0/nan (1.0/12.0) | 9.14 (-0.1) | 1.17 (-1.16) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |
| ARM | 2025-01-04 | 2025-01-25 | 3 | `peak_window` | 39 | 7.66 [0, 30.5] | 23.9 | under_pred | Army Day | 0.051 (nan) | 78.0 | 4.0/0.0 (4.0/0.0) | 13.88 (1.12) | -0.97 (-1.37) | `holiday_reporting_distortion | surge_peak_undershoot` |
| ARM | 2025-11-08 | 2025-11-15 | 1 | `peak_window` | 34 | 7.79 [3.23, 20.5] | 22.2 | under_pred | — | 0.0 (0.0) | 20.0 | 0.0/0.0 (0.0/0.0) | 18.09 (2.21) | 8.89 (-0.39) | `surge_peak_undershoot | pm25_inversion_anomaly` |

### `chronos_2` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2025-01-04 | 2025-01-25 | 3 | `peak_window` | 39 | 3.84 [0.368, 24] | 28 | under_pred | Army Day | 0.051 (nan) | 78.0 | 4.0/0.0 (4.0/0.0) | 13.88 (1.12) | -0.97 (-1.37) | `holiday_reporting_distortion | surge_peak_undershoot` |
| ARM | 2023-12-23 | 2024-01-06 | 2 | `post_peak_decline` | 10 | 43.1 [22.8, 63.1] | 26.9 | over_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.333 (0.29) | 39.0 | 13.0/nan (1.0/12.0) | 9.14 (-0.1) | 1.17 (-1.16) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |
| ARM | 2023-10-28 | 2023-11-18 | 3 | `peak_window` | 52 | 19.1 [4.43, 39.5] | 26.6 | under_pred | — | 0.014 (nan) | 73.0 | nan/1.0 (nan/nan) | 9.51 (-0.01) | 10.08 (-0.27) | `surge_peak_undershoot` |
| ARM | 2025-03-01 | 2025-03-29 | 4 | `post_peak_decline` | 37 | 5.05 [0.121, 21.4] | 26.4 | under_pred | Women's Day | 0.0 (-0.056) | 8.0 | 0.0/0.0 (0.0/0.0) | 10.46 (0.24) | 9.46 (-0.33) | `holiday_reporting_distortion` |
| ARM | 2025-11-08 | 2025-11-15 | 1 | `peak_window` | 34 | 9.18 [2.62, 21.2] | 20.9 | under_pred | — | 0.0 (0.0) | 20.0 | 0.0/0.0 (0.0/0.0) | 18.09 (2.21) | 8.89 (-0.39) | `surge_peak_undershoot | pm25_inversion_anomaly` |

### `lgbm_quantile` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2023-11-11 | 2023-12-09 | 4 | `post_peak_decline` | 51 | 109 [23.9, 733] | 138 | over_pred | — | 0.011 (-0.003) | 87.0 | 1.0/nan (nan/1.0) | 10.08 (0.14) | 4.73 (-0.8) | `post_peak_overshoot` |
| ARM | 2023-11-11 | 2023-12-02 | 3 | `peak_window` | 36 | 92.3 [23, 629] | 123 | over_pred | — | 0.021 (0.007) | 47.0 | 1.0/nan (nan/1.0) | 6.67 (-0.74) | 4.14 (-0.86) | `peak_timing_or_magnitude_overshoot` |
| ARM | 2023-11-11 | 2023-11-25 | 2 | `peak_window` | 41 | 88.1 [21.1, 248] | 54.8 | over_pred | — | nan (nan) | 87.0 | nan/nan (nan/nan) | 5.35 (-1.08) | 6.24 (-0.65) | `peak_timing_or_magnitude_overshoot` |
| ARM | 2023-11-18 | 2023-12-16 | 4 | `post_peak_decline` | 35 | 95.4 [28, 183] | 50.1 | over_pred | — | 0.025 (0.012) | 119.0 | 3.0/nan (nan/3.0) | 7.31 (-0.58) | 4.15 (-0.86) | `post_peak_overshoot` |
| ARM | 2023-12-09 | 2024-01-06 | 4 | `post_peak_decline` | 10 | 51 [32.3, 134] | 40.8 | over_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.333 (0.322) | 39.0 | 13.0/nan (1.0/12.0) | 9.14 (-0.1) | 1.17 (-1.16) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |

## ARM — `positivity_rate`

### `timesfm_3p0` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2023-12-09 | 2024-01-06 | 4 | `onset_acceleration` | 0.333 | 0.011 [0.005, 0.095] | 0.299 | under_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.333 (0.322) | 39.0 | 13.0/nan (1.0/12.0) | 9.14 (-0.1) | 1.17 (-1.16) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2026-01-03 | 2026-01-31 | 4 | `inter_epidemic_baseline` | 0 | 0.326 [0.121, 0.679] | 0.267 | over_pred | Army Day | 0.0 (-0.3) | 18.0 | 0.0/0.0 (0.0/0.0) | 20.76 (2.89) | -2.42 (-1.51) | `holiday_reporting_distortion | pm25_inversion_anomaly | cold_snap_anomaly | low_specimen_denominator_noise | viral_positivity_shift` |
| ARM | 2023-12-30 | 2024-01-20 | 3 | `peak_window` | 0.411 | 0.108 [0.048, 0.296] | 0.245 | under_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.411 (0.354) | 107.0 | 44.0/nan (nan/44.0) | 8.74 (-0.21) | -0.69 (-1.34) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2025-11-15 | 2025-12-13 | 4 | `onset_acceleration` | 0.262 | 0.003 [0, 0.065] | 0.241 | under_pred | — | 0.262 (0.262) | 42.0 | 11.0/0.0 (0.0/11.0) | 17.35 (2.01) | 4.2 (-0.85) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| ARM | 2025-11-15 | 2025-12-06 | 3 | `onset_acceleration` | 0.225 | 0.001 [0, 0.041] | 0.213 | under_pred | — | 0.225 (0.225) | 40.0 | 9.0/0.0 (0.0/9.0) | 19.53 (2.58) | 1.97 (-1.08) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |

### `chronos_2` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2023-12-30 | 2024-01-27 | 4 | `peak_window` | 0.424 | 0.084 [0.015, 0.289] | 0.279 | under_pred | Army Day | 0.424 (0.366) | 92.0 | 39.0/nan (nan/39.0) | 6.57 (-0.77) | -0.37 (-1.31) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2023-12-30 | 2024-01-20 | 3 | `peak_window` | 0.411 | 0.086 [0.023, 0.249] | 0.276 | under_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.411 (0.354) | 107.0 | 44.0/nan (nan/44.0) | 8.74 (-0.21) | -0.69 (-1.34) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2026-01-03 | 2026-01-31 | 4 | `inter_epidemic_baseline` | 0 | 0.303 [0.109, 0.471] | 0.245 | over_pred | Army Day | 0.0 (-0.3) | 18.0 | 0.0/0.0 (0.0/0.0) | 20.76 (2.89) | -2.42 (-1.51) | `holiday_reporting_distortion | pm25_inversion_anomaly | cold_snap_anomaly | low_specimen_denominator_noise | viral_positivity_shift` |
| ARM | 2023-12-30 | 2024-01-06 | 1 | `onset_acceleration` | 0.333 | 0.069 [0.035, 0.145] | 0.242 | under_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.333 (0.276) | 39.0 | 13.0/nan (1.0/12.0) | 9.14 (-0.1) | 1.17 (-1.16) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2025-11-15 | 2025-12-13 | 4 | `onset_acceleration` | 0.262 | 0.001 [0, 0.07] | 0.242 | under_pred | — | 0.262 (0.262) | 42.0 | 11.0/0.0 (0.0/11.0) | 17.35 (2.01) | 4.2 (-0.85) | `surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |

### `lgbm_quantile` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| ARM | 2024-11-30 | 2024-12-28 | 4 | `peak_window` | 0 | 0.262 [0.054, 0.604] | 0.212 | over_pred | New Year's Eve; New Year's Holiday | 0.0 (-0.071) | 26.0 | 0.0/0.0 (0.0/0.0) | 16.92 (1.9) | 0.84 (-1.19) | `holiday_reporting_distortion | peak_timing_or_magnitude_overshoot | pm25_inversion_anomaly` |
| ARM | 2024-11-16 | 2024-12-14 | 4 | `peak_window` | 0 | 0.228 [0.007, 0.516] | 0.176 | over_pred | — | 0.0 (0.0) | 38.0 | 0.0/0.0 (0.0/0.0) | 17.45 (2.04) | 0.24 (-1.25) | `peak_timing_or_magnitude_overshoot | pm25_inversion_anomaly` |
| ARM | 2023-12-02 | 2023-12-30 | 4 | `inter_epidemic_baseline` | 0.057 | 0.264 [0.042, 0.638] | 0.152 | over_pred | New Year's Eve; New Year's Holiday; Armenian Christmas | 0.057 (0.036) | 87.0 | 5.0/nan (1.0/4.0) | 5.08 (-1.15) | 1.58 (-1.12) | `holiday_reporting_distortion` |
| ARM | 2023-12-23 | 2024-01-20 | 4 | `peak_window` | 0.411 | 0.129 [0.021, 0.483] | 0.146 | under_pred | — | 0.411 (0.368) | 107.0 | 44.0/nan (nan/44.0) | 8.74 (-0.21) | -0.69 (-1.34) | `surge_peak_undershoot | viral_positivity_shift` |
| ARM | 2024-02-24 | 2024-03-23 | 4 | `post_peak_decline` | 0.086 | 0.298 [0.139, 0.363] | 0.145 | over_pred | — | 0.086 (-0.184) | 58.0 | 5.0/nan (nan/5.0) | 6.75 (-0.72) | 6.11 (-0.66) | `post_peak_overshoot | viral_positivity_shift` |

## WHO_Europe_Comparators — `sari`

### `timesfm_3p0` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| EST | 2026-11-14 | 2026-12-12 | 4 | `inter_epidemic_baseline` | 99 | 413 [294, 586] | 280 | over_pred | — | 0.043 (0.03) | 2587.0 | 105.0/6.0 (0.0/0.0) | 3.64 (-1.07) | 0.34 (-0.82) | `structural_turning_point_miss` |
| GEO | 2025-01-04 | 2025-01-18 | 2 | `peak_window` | 367 | 132 [83.3, 204] | 213 | under_pred | Orthodox Christmas; Epiphany | 0.369 (0.202) | 84.0 | 14.0/17.0 (14.0/0.0) | 7.07 (-0.67) | 4.81 (-1.05) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| EST | 2024-10-12 | 2024-11-09 | 4 | `inter_epidemic_baseline` | 423 | 676 [501, 935] | 204 | over_pred | — | 0.0 (-0.001) | 2293.0 | 0.0/0.0 (0.0/0.0) | 4.15 (-0.86) | 6.19 (-0.13) | `structural_turning_point_miss` |
| EST | 2025-12-06 | 2026-01-03 | 4 | `peak_window` | 729 | 469 [349, 655] | 201 | under_pred | Christmas Eve; Christmas Day; Boxing Day; New Year's Day | 0.061 (0.023) | 4140.0 | 252.0/2.0 (28.0/0.0) | 5.14 (-0.46) | -4.69 (-1.42) | `holiday_reporting_distortion | surge_peak_undershoot` |
| EST | 2025-11-29 | 2025-12-27 | 4 | `peak_window` | 645 | 425 [312, 583] | 171 | under_pred | Christmas Eve; Christmas Day; Boxing Day; New Year's Day | 0.099 (0.083) | 4141.0 | 407.0/5.0 (29.0/0.0) | 3.46 (-1.15) | 1.81 (-0.65) | `holiday_reporting_distortion | surge_peak_undershoot` |

### `chronos_2` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| EST | 2026-11-14 | 2026-12-12 | 4 | `inter_epidemic_baseline` | 99 | 398 [285, 573] | 267 | over_pred | — | 0.043 (0.03) | 2587.0 | 105.0/6.0 (0.0/0.0) | 3.64 (-1.07) | 0.34 (-0.82) | `structural_turning_point_miss` |
| EST | 2023-10-07 | 2023-11-04 | 4 | `inter_epidemic_baseline` | 706 | 397 [240, 614] | 242 | under_pred | — | 0.004 (0.004) | 2863.0 | 11.0/0.0 (1.0/0.0) | 4.94 (-0.54) | 4.26 (-0.36) | `structural_turning_point_miss` |
| EST | 2025-12-06 | 2026-01-03 | 4 | `peak_window` | 729 | 454 [359, 599] | 231 | under_pred | Christmas Eve; Christmas Day; Boxing Day; New Year's Day | 0.061 (0.023) | 4140.0 | 252.0/2.0 (28.0/0.0) | 5.14 (-0.46) | -4.69 (-1.42) | `holiday_reporting_distortion | surge_peak_undershoot` |
| GEO | 2025-01-04 | 2025-01-18 | 2 | `peak_window` | 367 | 121 [75.8, 190] | 224 | under_pred | Orthodox Christmas; Epiphany | 0.369 (0.202) | 84.0 | 14.0/17.0 (14.0/0.0) | 7.07 (-0.67) | 4.81 (-1.05) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| EST | 2023-10-07 | 2023-10-21 | 2 | `onset_acceleration` | 607 | 383 [285, 506] | 187 | under_pred | — | 0.0 (0.0) | 2218.0 | 0.0/0.0 (0.0/0.0) | 3.47 (-1.14) | 4.21 (-0.36) | `surge_peak_undershoot` |

### `lgbm_quantile` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| EST | 2026-11-28 | 2026-12-12 | 2 | `inter_epidemic_baseline` | 99 | 356 [344, 437] | 257 | over_pred | — | 0.043 (0.014) | 2587.0 | 105.0/6.0 (0.0/0.0) | 3.64 (-1.07) | 0.34 (-0.82) | `structural_turning_point_miss` |
| EST | 2025-12-06 | 2026-01-03 | 4 | `peak_window` | 729 | 481 [332, 543] | 236 | under_pred | Christmas Eve; Christmas Day; Boxing Day; New Year's Day | 0.061 (0.023) | 4140.0 | 252.0/2.0 (28.0/0.0) | 5.14 (-0.46) | -4.69 (-1.42) | `holiday_reporting_distortion | surge_peak_undershoot` |
| EST | 2023-10-14 | 2023-11-04 | 3 | `inter_epidemic_baseline` | 706 | 515 [259, 552] | 197 | under_pred | — | 0.004 (0.004) | 2863.0 | 11.0/0.0 (1.0/0.0) | 4.94 (-0.54) | 4.26 (-0.36) | `structural_turning_point_miss` |
| GEO | 2024-12-21 | 2025-01-18 | 4 | `peak_window` | 367 | 157 [117, 237] | 186 | under_pred | Orthodox Christmas; Epiphany | 0.369 (0.232) | 84.0 | 14.0/17.0 (14.0/0.0) | 7.07 (-0.67) | 4.81 (-1.05) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| EST | 2025-02-08 | 2025-03-08 | 4 | `peak_window` | 670 | 492 [405, 512] | 176 | under_pred | Independence Day | 0.07 (0.022) | 4058.0 | 157.0/127.0 (9.0/3.0) | 5.83 (-0.18) | 3.89 (-0.4) | `holiday_reporting_distortion | surge_peak_undershoot` |

## WHO_Europe_Comparators — `ili`

### `timesfm_3p0` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| LTU | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 1.24e+04 | 336 [0, 2.38e+03] | 1.14e+04 | under_pred | All Souls' Day | 0.445 (0.431) | 476.0 | 212.0/nan (8.0/126.0) | 8.48 (-0.1) | 4.45 (-0.49) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| LTU | 2025-11-22 | 2025-12-20 | 4 | `peak_window` | 1.38e+04 | 1.71e+03 [569, 4.97e+03] | 1.11e+04 | under_pred | Christmas Eve; Christmas Day; Second Day of Christmas | 0.416 (0.353) | 461.0 | 192.0/nan (17.0/47.0) | 20.09 (3.01) | 1.96 (-0.79) | `holiday_reporting_distortion | surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| LTU | 2026-01-24 | 2026-02-21 | 4 | `post_peak_decline` | 3.23e+03 | 1.52e+04 [7.6e+03, 2.91e+04] | 9.96e+03 | over_pred | Restoration of the State Day | 0.258 (-0.359) | 431.0 | 111.0/nan (25.0/32.0) | 10.77 (0.51) | -9.56 (-2.17) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | viral_positivity_shift` |
| LTU | 2025-12-13 | 2026-01-10 | 4 | `post_peak_decline` | 5.85e+03 | 1.83e+04 [7.59e+03, 4.24e+04] | 9.66e+03 | over_pred | New Year's Day | 0.261 (-0.184) | 463.0 | 121.0/nan (8.0/72.0) | 11.72 (0.77) | -6.69 (-1.83) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | viral_positivity_shift` |
| POL | 2023-12-02 | 2023-12-23 | 3 | `post_peak_decline` | 4.19e+03 | 1.51e+04 [9.58e+03, 2.3e+04] | 9.25e+03 | over_pred | Christmas Day; Second Day of Christmas | 0.358 (0.239) | 173.0 | 49.0/13.0 (5.0/0.0) | 12.3 (-0.63) | 4.13 (-0.72) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |

### `chronos_2` (`univariate`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| LTU | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 1.24e+04 | 901 [233, 4.94e+03] | 1.02e+04 | under_pred | All Souls' Day | 0.445 (0.431) | 476.0 | 212.0/nan (8.0/126.0) | 8.48 (-0.1) | 4.45 (-0.49) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| LTU | 2025-11-22 | 2025-12-20 | 4 | `peak_window` | 1.38e+04 | 2.29e+03 [710, 7.33e+03] | 1e+04 | under_pred | Christmas Eve; Christmas Day; Second Day of Christmas | 0.416 (0.353) | 461.0 | 192.0/nan (17.0/47.0) | 20.09 (3.01) | 1.96 (-0.79) | `holiday_reporting_distortion | surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| POL | 2023-12-02 | 2023-12-23 | 3 | `post_peak_decline` | 4.19e+03 | 1.34e+04 [8.86e+03, 1.93e+04] | 7.83e+03 | over_pred | Christmas Day; Second Day of Christmas | 0.358 (0.239) | 173.0 | 49.0/13.0 (5.0/0.0) | 12.3 (-0.63) | 4.13 (-0.72) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |
| LTU | 2026-01-24 | 2026-02-21 | 4 | `post_peak_decline` | 3.23e+03 | 1.29e+04 [5.81e+03, 2.03e+04] | 7.65e+03 | over_pred | Restoration of the State Day | 0.258 (-0.359) | 431.0 | 111.0/nan (25.0/32.0) | 10.77 (0.51) | -9.56 (-2.17) | `holiday_reporting_distortion | post_peak_overshoot | cold_snap_anomaly | viral_positivity_shift` |
| LTU | 2026-01-31 | 2026-02-28 | 4 | `post_peak_decline` | 2.4e+03 | 1.18e+04 [5.36e+03, 1.83e+04] | 7.54e+03 | over_pred | Restoration of the State Day | 0.201 (-0.475) | 412.0 | 83.0/nan (15.0/28.0) | 14.32 (1.47) | 0.09 (-1.02) | `holiday_reporting_distortion | post_peak_overshoot | viral_positivity_shift` |

### `lgbm_quantile` (`env_holiday`)

| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |
|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|
| LTU | 2025-11-22 | 2025-12-20 | 4 | `peak_window` | 1.38e+04 | 910 [434, 2.69e+03] | 1.22e+04 | under_pred | Christmas Eve; Christmas Day; Second Day of Christmas | 0.416 (0.353) | 461.0 | 192.0/nan (17.0/47.0) | 20.09 (3.01) | 1.96 (-0.79) | `holiday_reporting_distortion | surge_peak_undershoot | pm25_inversion_anomaly | viral_positivity_shift` |
| LTU | 2025-11-15 | 2025-12-13 | 4 | `peak_window` | 1.24e+04 | 685 [293, 1.43e+03] | 1.14e+04 | under_pred | All Souls' Day | 0.445 (0.431) | 476.0 | 212.0/nan (8.0/126.0) | 8.48 (-0.1) | 4.45 (-0.49) | `holiday_reporting_distortion | surge_peak_undershoot | viral_positivity_shift` |
| LTU | 2025-01-04 | 2025-02-01 | 4 | `peak_window` | 1.07e+04 | 1.32e+03 [713, 3.4e+03] | 8.54e+03 | under_pred | Christmas Eve; Christmas Day; Second Day of Christmas; New Year's Day | 0.31 (-0.009) | 901.0 | 264.0/15.0 (132.0/48.0) | 11.75 (0.78) | 4.93 (-0.44) | `holiday_reporting_distortion | surge_peak_undershoot` |
| LTU | 2025-01-11 | 2025-01-25 | 2 | `peak_window` | 1.07e+04 | 1.48e+03 [683, 3.27e+03] | 8.48e+03 | under_pred | New Year's Day | 0.272 (0.001) | 1016.0 | 257.0/19.0 (141.0/39.0) | 17.48 (2.31) | 1.7 (-0.82) | `holiday_reporting_distortion | surge_peak_undershoot | pm25_inversion_anomaly` |
| LTU | 2026-01-03 | 2026-01-31 | 4 | `post_peak_decline` | 1.23e+04 | 5.35e+03 [1.18e+03, 5.61e+03] | 7.23e+03 | under_pred | Christmas Eve; Christmas Day; Second Day of Christmas; New Year's Day | 0.676 (0.307) | 426.0 | 288.0/nan (69.0/103.0) | 9.5 (0.17) | -9.34 (-2.15) | `holiday_reporting_distortion | cold_snap_anomaly | viral_positivity_shift` |
