# Table 2. Tier 2 Armenia & WHO Europe Transfer Results and NCDC Deployment Matrix

## Table 2A. Tier 2 Sentinel Surveillance Transfer (Strictly Separated Targets, h=1–4)

### SARI Hospitalizations (counts)

| Model | Covariate Tier | ARM Retro h=1–4 WIS (MASE, Cov80) | All-WHO Retro h=1–4 WIS (MASE, Cov80) | ARM Prosp. h=1–4 WIS |
| :--- | :--- | ---: | ---: | ---: |
| TimesFM 3.0 | +Env/Holiday | 23.33 (0.636, 81.7%) | **25.65** (0.568, 82.8%) | 20.27 |
| TimesFM 3.0 | Univariate | 24.20 (0.660, 77.2%) | 27.03 (0.598, 80.8%) | 20.64 |
| Chronos-2 | +Env/Holiday | 23.15 (0.616, 76.7%) | 26.94 (0.587, 77.8%) | 20.25 |
| Chronos-2 | Univariate | 24.08 (0.655, 77.0%) | 27.25 (0.611, 77.9%) | 20.57 |
| TimesFM 2.5 | Univariate | 23.56 (0.637, 74.8%) | 26.86 (0.594, 78.6%) | 21.14 |
| LightGBM | +Env/Holiday | **22.93** (0.620, 70.8%) | 28.19 (0.649, 72.8%) | 21.11 |
| LightGBM | Univariate | 23.45 (0.640, 68.6%) | 28.20 (0.645, 71.3%) | 20.79 |
| Harm. ARIMAX | +Env/Holiday | 24.13 (0.645, 74.3%) | 29.99 (0.619, 85.3%) | 22.50 |
| Harm. ARIMAX | Univariate | 24.60 (0.659, 74.0%) | 29.80 (0.613, 84.6%) | 21.81 |
| AutoETS | Univariate | 24.58 (0.656, 71.5%) | 32.38 (0.644, 84.4%) | 25.02 |
| Flat Persistence | Univariate | 27.42 (0.722, 78.0%) | 30.22 (0.667, 76.4%) | 28.21 |
| Seasonal Naive 52w | Univariate | 35.67 (0.930, 89.6%) | 47.41 (0.992, 82.1%) | 19.21 |

### ILI Cases (counts)

| Model | Covariate Tier | ARM Retro h=1–4 WIS (MASE, Cov80) | All-WHO Retro h=1–4 WIS (MASE, Cov80) | ARM Prosp. h=1–4 WIS |
| :--- | :--- | ---: | ---: | ---: |
| TimesFM 3.0 | +Env/Holiday | 5.89 (0.647, 82.4%) | 318.29 (0.890, 79.4%) | 4.49 |
| TimesFM 3.0 | Univariate | 5.82 (0.639, 82.7%) | 315.12 (0.860, 77.6%) | 4.17 |
| Chronos-2 | +Env/Holiday | 5.94 (0.639, 84.4%) | 330.29 (0.901, 78.6%) | 5.00 |
| Chronos-2 | Univariate | **5.69** (0.616, 82.9%) | 339.33 (0.910, 78.2%) | 4.09 |
| TimesFM 2.5 | Univariate | 5.83 (0.636, 78.7%) | **306.17** (0.863, 79.4%) | 4.12 |
| LightGBM | +Env/Holiday | 7.15 (0.752, 78.2%) | 420.56 (1.071, 66.1%) | 4.98 |
| LightGBM | Univariate | 7.95 (0.807, 82.9%) | 404.22 (1.037, 67.3%) | 4.17 |
| Harm. ARIMAX | +Env/Holiday | 7.26 (0.650, 92.1%) | 377.32 (0.970, 85.2%) | 4.81 |
| Harm. ARIMAX | Univariate | 6.85 (0.606, 92.1%) | 398.59 (0.985, 84.9%) | 4.79 |
| AutoETS | Univariate | 7.56 (0.670, 91.3%) | 500.47 (1.156, 85.5%) | 5.37 |
| Flat Persistence | Univariate | 6.66 (0.701, 80.9%) | 422.17 (1.051, 67.4%) | 5.45 |
| Seasonal Naive 52w | Univariate | 9.88 (1.115, 85.4%) | 561.65 (1.291, 75.9%) | 4.49 |

### FluNet Positivity Rate (0–1)

| Model | Covariate Tier | ARM Retro h=1–4 WIS (MASE, Cov80) | All-WHO Retro h=1–4 WIS (MASE, Cov80) | ARM Prosp. h=1–4 WIS |
| :--- | :--- | ---: | ---: | ---: |
| TimesFM 3.0 | +Env/Holiday | 0.0449 (0.486, 72.8%) | 0.0668 (0.779, 73.5%) | 0.0082 |
| TimesFM 3.0 | Univariate | 0.0435 (0.460, 74.8%) | 0.0667 (0.779, 74.2%) | 0.0085 |
| Chronos-2 | +Env/Holiday | 0.0429 (0.488, 79.3%) | 0.0687 (0.800, 72.7%) | 0.0082 |
| Chronos-2 | Univariate | **0.0425** (0.469, 78.7%) | 0.0684 (0.808, 68.9%) | 0.0076 |
| TimesFM 2.5 | Univariate | 0.0427 (0.459, 74.2%) | 0.0667 (0.771, 71.3%) | 0.0096 |
| LightGBM | +Env/Holiday | 0.0498 (0.620, 61.9%) | 0.0705 (0.979, 62.1%) | 0.0109 |
| LightGBM | Univariate | 0.0438 (0.499, 72.0%) | **0.0660** (0.810, 65.8%) | 0.0143 |
| Harm. ARIMAX | +Env/Holiday | 0.0444 (0.521, 83.8%) | 0.0724 (0.855, 77.6%) | 0.0178 |
| Harm. ARIMAX | Univariate | 0.0461 (0.540, 83.5%) | 0.0736 (0.891, 77.5%) | 0.0197 |
| AutoETS | Univariate | 0.0463 (0.520, 81.5%) | 0.0777 (0.904, 79.5%) | 0.0136 |
| Flat Persistence | Univariate | 0.0479 (0.520, 85.7%) | 0.0776 (0.886, 78.0%) | 0.0104 |
| Seasonal Naive 52w | Univariate | 0.0691 (0.774, 95.5%) | 0.1014 (1.161, 84.2%) | 0.0476 |

## Table 2B. Practical Deployment & Licensing Matrix for Armenia NCDC

| Model | License | Covariate Support | Full-Backtest Runtime (112 US / 113 WHO) | Peak VRAM (US / WHO SARI) | Operational Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TimesFM 3.0 | Non-Commercial Research (Google) | Univariate + Past & Future Cov. | T4 GPU: 266.4s US / 38.2s WHO SARI | 1,564.5 / 1,327.2 MB | Research benchmark only (license restricts routine NCDC ops) |
| Chronos-2 | Apache-2.0 (Amazon) | Univariate + Past & Future Cov. | T4 GPU: 194.1s US / 22.2s WHO SARI | 497.5 / 499.0 MB | Primary open-license TSFM for Armenia NCDC (+ACI) |
| TimesFM 2.5 | Apache-2.0 (Google) | Univariate core (evaluated univariate) | T4 GPU: 50.0s US / 38.9s WHO SARI | 1,273.4 / 1,273.4 MB | Open-license univariate fallback (strong WHO ILI/SARI) |
| Global LightGBM Quantile | MIT (Microsoft) | Univariate + Past & Future Cov. | CPU: 1,946.2s (32.4 min) US / 401.6s (6.7 min) WHO SARI | N/A (CPU RAM) | Co-primary tabular model (#1 ARM SARI 22.93) + per-region ACI |
| Harmonic ARIMAX | BSD-3 / Apache-2.0 (statsforecast) | Fourier + Past Cov. | CPU: 2,414.8s (40.2 min) US / 334.2s (5.6 min) WHO SARI | N/A (CPU RAM) | Transparent classical comparator for auditability |
| CDC FluSight Ensemble | Public Domain (US CDC Hub) | Multi-team reference hub | Published weekly (US only) | N/A | Reference benchmark only (not available for Armenia) |

*Notes:* Runtimes are logged full-backtest totals spanning 112 US / 113 WHO SARI rolling origins (including per-origin retraining for CPU baselines). Per weekly WHO origin, TSFM GPU inference is `<0.5s` (`0.20s` Chronos-2, `0.34s` TimesFM 3.0/2.5), and single-country weekly CPU inference is `<0.5s` (`~3.0–3.6s` per 7-country WHO refit).

