# Table 1. Tier 1 US Influenza Hospital Admissions (50 States + DC): Retrospective vs. Post-Release Prospective Leaderboard

Full training history (`history=full`). Strictly separates Retrospective (2023–2026: 101 weekly origins, 85 FluSight-matched) from post-release Prospective holdout (Oct–Dec 2026, after TimesFM 3.0's Aug 31, 2026 release: 11 weekly origins of which 10 had realized outcomes, `n=1,734`).

| Model | Covariate Tier | Retro h=1–4 All-101 WIS (MASE, Cov80) | Retro h=1–4 FS-85 WIS (MASE, Cov80) | Retro h=5–8 All-101 WIS (Cov80) | Prosp. h=1–4 WIS (MASE, Cov80) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| TimesFM 3.0 | +Env/Holiday+ED | 64.07 (0.830, 77.2%) | 70.23 (0.912, 76.1%) | 112.36 (75.9%) | 55.67 (0.699, 86.9%) |
| TimesFM 3.0 | Univariate | 68.37† (0.864, 73.8%) | 73.13 (0.936, 72.9%) | 117.06† (71.1%) | 51.46† (0.696, 84.0%) |
| TimesFM 3.0 | +Env/Holiday | 67.48*† (0.877, 74.6%) | 73.75 (0.963, 72.8%) | 115.95† (73.5%) | 56.98 (0.710, 87.1%) |
| TimesFM 2.5 | Univariate | 71.40 (0.890, 77.6%) | 76.95 (0.968, 76.0%) | 125.47 (68.2%) | 53.90 (0.683, 88.2%) |
| CDC FluSight Ens. | CDC Reference Ensemble | -- (85 origins only) | 77.34† (0.958, 75.2%) | -- | 44.73*† (0.578, 92.4%) |
| Chronos-2 | Univariate | 75.43*† (0.952, 73.0%) | 82.78 (1.046, 73.5%) | 129.98† (66.3%) | 52.35 (0.706, 87.6%) |
| Harm. ARIMAX | +Env/Holiday | 78.68 (1.002, 74.8%) | 85.67 (1.094, 75.9%) | 130.18 (62.2%) | 65.75 (0.823, 94.9%) |
| Harm. ARIMAX | Univariate | 78.58*† (1.005, 74.4%) | 85.81 (1.101, 75.5%) | 130.02† (62.6%) | 62.18 (0.807, 94.5%) |
| Harm. ARIMAX | +Env/Holiday+ED | 78.63*† (0.965, 72.1%) | 86.40 (1.062, 73.4%) | 140.59† (54.7%) | 63.59 (0.785, 85.8%) |
| Chronos-2 | +Env/Holiday+ED | 80.23*† (1.016, 72.5%) | 89.21 (1.130, 73.2%) | 136.32† (68.0%) | 58.98 (0.770, 88.6%) |
| Chronos-2 | +Env/Holiday | 82.14 (1.041, 71.9%) | 91.40 (1.159, 72.3%) | 138.99 (67.9%) | 61.12 (0.803, 88.4%) |
| LightGBM | +Env/Holiday+ED | 87.78† (0.955, 53.1%) | 94.54 (1.037, 50.7%) | 118.04 (44.5%) | 56.46 (0.694, 78.4%) |
| LightGBM | Univariate | 89.97 (0.980, 52.3%) | 96.49 (1.059, 50.2%) | 120.71 (44.5%) | 66.99 (0.779, 71.4%) |
| LightGBM | +Env/Holiday | 91.78 (1.006, 52.3%) | 98.63 (1.090, 50.0%) | 121.03 (45.1%) | 68.09 (0.791, 72.1%) |
| Flat Persistence | Univariate | 105.22 (1.130, 57.6%) | 117.77 (1.265, 51.8%) | 203.28 (55.1%) | 87.21 (0.956, 52.8%) |
| AutoETS | Univariate | 111.19 (1.386, 77.1%) | 125.87 (1.574, 78.8%) | 301.50 (65.0%) | 60.54 (0.761, 95.7%) |
| Seasonal Naive 52w | Univariate | 159.54 (1.677, 59.0%) | 177.15 (1.870, 53.3%) | 157.62 (59.0%) | 169.87 (1.747, 48.4%) |

*Significance markers* (paired two-sided tests vs. `TimesFM 3.0 (+Env+ED)` with step-up Benjamini–Hochberg FDR correction within split × horizon family): `*` DM HAC `q < 0.05`; `†` Wilcoxon signed-rank `q < 0.05`. Retrospective `h=1–4` markers appear on `All-101` for the 7 tested non-FluSight models and on `FS-85` for `CDC FluSight Ens.` (Fig 1A displays the same retrospective `h=1–4` family markers alongside FS-85 bars). Note: in the early-season Prospective holdout (`Oct–Dec 2026`), `CDC FluSight Ensemble` significantly outperformed `TimesFM 3.0 (+Env+ED)` (44.73 vs. 55.67; DM `q = 0.030`, Wilcoxon `q = 0.013`).

*US National aggregate (separate scale, n=404 retrospective h=1–4 origins)*: `TimesFM 3.0 (+Env+ED)` WIS = **2,614.1** vs. `CDC FluSight Ensemble` WIS = **3,278.8** (**-20.3%**, `n=340` FluSight-matched).
