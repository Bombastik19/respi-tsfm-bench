# respi-tsfm-bench

[![Code License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache--2.0-blue.svg)](LICENSE)
[![Data: 100% Public / Zero IRB](https://img.shields.io/badge/Data-100%25_Public_/_Zero_IRB-green.svg)](#data-sources--ethical-governance)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25499040.svg)](https://doi.org/10.5281/zenodo.25499040)

A reproducible, zero-leakage public-health forecasting benchmark comparing native-covariate time-series foundation models (**TimesFM 3.0**, **Chronos-2**) and legacy univariate **TimesFM 2.5** against strong classical, tabular, and operational ensemble baselines (**Seasonal Naive 52w**, **Flat Persistence**, **AutoETS**, **Harmonic ARIMAX**, **Global LightGBM Quantile**, **CDC FluSight Ensemble**) across **US influenza hospitalizations (Tier 1)** and **Armenia / WHO Europe sentinel surveillance (Tier 2)**.

---

## Core Research Questions

1. **Overall & Turning Points:** Do zero-shot multivariate foundation models outperform classical/tabular baselines and the CDC FluSight Ensemble on `1–4 week` (primary) and `5–8 week` (secondary) forecasts — especially during epidemic onset acceleration and peak ± 2 weeks?
2. **Covariate Value:** Does adding population-weighted environmental covariates (ERA5 weather, CAMS PM2.5 / NO2 / O3, regional holidays) and leading health-system signals (US NSSP ED visits) improve probabilistic accuracy?
3. **Low-Data Transfer & Practical Deployment:** Where is the training-history crossover (`26w / 52w / 104w / full`) vs. LightGBM, how well do zero-shot TSFMs transfer to Armenia's WHO sentinel surveillance (`SARI`, `ILI`, `FluNet positivity`), and what licensing/VRAM trade-offs govern routine deployment at Armenia's NCDC?

---

## Headline Results

> Targets and splits are strictly separated: Tier 1 US admissions are never pooled with Tier 2 WHO targets; SARI, ILI, and positivity are never pooled; Retrospective (`2023–2026`) is strictly separated from the post-release Prospective holdout (`Oct–Dec 2026`, after TimesFM 3.0's Aug 31, 2026 release).

### Tier 1 — US Influenza Hospitalizations (50 States + DC, `h=1–4`, full history)

| Metric / Split | Top Model | Reference / Comparator | Key Finding |
| :--- | :--- | :--- | :--- |
| **Retro FS-85 matched** (`n=17,334`) | **TimesFM 3.0 (`+Env+ED`)**: **70.23** (MASE `0.912`, Cov80 `76.1%`) | CDC FluSight Ensemble: **77.34** | **−9.2%** WIS (Wilcoxon `q=0.025`; DM `q=0.377`) |
| **Retro Onset Acceleration** (`n=1,549`) | **TimesFM 3.0 (`+Env+ED`)**: **109.76** | CDC FluSight Ensemble: **155.42** | **−29.4%** WIS (DM `q=0.038`, Wilcoxon `q=0.0004`) |
| **Retro Peak ±2 Weeks** (`n=2,914`) | **TimesFM 3.0 (`+Env+ED`)**: **179.73** | CDC FluSight Ensemble: **214.71** | **−16.3%** WIS (DM `q=0.045`) |
| **Retro Post-Peak Decline** (`n=4,582`) | **CDC FluSight Ensemble**: **66.02** | TimesFM 3.0 (`+Env+ED`): **78.31** | FluSight wins (Wilcoxon `q=0.008`) — strong complementarity |
| **Prospective Oct–Dec 2026** (`n=1,734`) | **CDC FluSight Ensemble**: **44.73** | TimesFM 3.0 Univ: **51.46** / Chronos-2 Univ: **52.35** | Early-season shift toward FluSight & univariate TSFMs |
| **ACI Calibration** (`h=1–4` retro) | LightGBM `+Env+ED` Cov80: **`53.1% → 80.7%`** | Rescaled `pop_quartile` ACI on Q4 95% width | **−33.5%** (TimesFM 3.0) to **−36.5%** (LightGBM) width |
| **2025–2026 Real-Time Backfill** (`n=5,712`) | 63.25% lag-0 NHSN counts revised >5% | Median lag-0 revision: **−8.11%** | Single-season damping penalty: −1.39% to −6.82% |

Full Table 1 & Table 2: [table1_us_leaderboard.md](results/tables/table1_us_leaderboard.md) | [table2_tier2_and_deployment.md](results/tables/table2_tier2_and_deployment.md)

### Tier 2 — Armenia (`ARM`) Zero-Shot Transfer (`h=1–4` Retrospective)

| Target (Strictly Separated) | #1 Model (WIS / MASE / Cov80) | Runner-Up | Notes |
| :--- | :--- | :--- | :--- |
| **SARI Hospitalizations** (`n=404`) | LightGBM (`+Env`): **22.93** (`0.620`, `70.8%`) | Chronos-2 (`+Env`): **23.15** / TimesFM 3.0 (`+Env`): **23.33** | Env/holiday covariates improved all three; statistically tied (`DM q > 0.84`) |
| **ILI Cases** (`n=404`) | Chronos-2 (`Univ`): **5.69** (`0.616`, `82.9%`) | TimesFM 3.0 (`Univ`): **5.82** / TimesFM 2.5: **5.83** | Also #1 in ARM early prospective (`4.09`) |
| **FluNet Positivity** (`n=357`) | Chronos-2 (`Univ`): **0.0425** (`0.469`, `78.7%`) | TimesFM 2.5: **0.0427** / TimesFM 3.0 (`Univ`): **0.0435** | Also #1 in ARM early prospective (`0.0076`) |

---

## Quickstart & Reproduction

### 1. Environment Setup (Python 3.10+ / 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. One-Command Offline Analysis Reproduction (from Saved Parquets)

Re-runs Gate 4 validation, ACI calibration, 2025–2026 backfill penalty summary, Phase 6 statistical tests & clinical error dossier, and Phase 7 figures/LaTeX tables without any network calls:

```bash
python run_all_analysis.py --skip-backfill-fetch
```

Useful flags:
- `python run_all_analysis.py` — full analysis using cached `data/processed/backfill_snapshots_2025_2026.parquet` (fetches Hubverse vintages if missing).
- `python run_all_analysis.py --skip-aci` — fast rerun skipping ACI parquet regeneration.
- `python run_all_analysis.py --verify-only` — checks that all 30 expected output files exist and are non-empty.

### 3. Full Test Suite (Zero-Leakage, Metrics, ACI, Stats, Release Checks)

```bash
pytest -v tests/
```

### 4. From-Scratch Data Ingestion & GPU Inference (Optional)

| Stage | Command / Notebook | Hardware |
| :--- | :--- | :--- |
| Phase 1 — Data Audit & Ingestion | `python src/data/audit_data.py && python src/data/make_configs.py && python src/data/ingest_us.py && python src/data/ingest_env.py && python src/data/build_panels.py` | CPU + Internet |
| Phase 3 — Classical & LightGBM Baselines (40 Parquets) | `python src/models/run_baselines.py` (`--dry-run` for 2 origins) | CPU (Kaggle recommended) |
| Phase 4 — Zero-Shot TSFMs (22 Parquets) | [notebooks/kaggle_phase4_tsfm.ipynb](notebooks/kaggle_phase4_tsfm.ipynb) (runs `src/models/run_tsfm.py`, requires `HF_TOKEN` secret for TimesFM 3.0) | Kaggle T4 GPU (~15 min) |
| Phase 5 — Real-Time TSFM Backfill (`2025–2026`) | [notebooks/kaggle_phase5_backfill_tsfm.ipynb](notebooks/kaggle_phase5_backfill_tsfm.ipynb) | Kaggle T4 GPU (~5 min) |
| Phase 5–7 — Full Analysis & Figures | `python run_all_analysis.py --skip-backfill-fetch` | CPU (~2 min) |

---

## Model & License Disclosures

| Component | License | Commercial / Routine Gov Ops? | Kaggle T4 Runtime & Peak VRAM (US / WHO SARI) |
| :--- | :--- | :--- | :--- |
| **`respi-tsfm-bench` codebase** | **Apache-2.0** ([LICENSE](LICENSE)) | Yes | — |
| **`amazon/chronos-2`** | **Apache-2.0** | Yes — **Primary open-license TSFM for Armenia NCDC** | `194.1s / 497.5 MB` (US `+Env+ED`), `22.2s / 499.0 MB` (SARI `+Env`) |
| **`google/timesfm-2.5-200m-pytorch`** | **Apache-2.0** | Yes — Open-license univariate fallback | `50.0s / 1,273.4 MB` (US), `38.9s / 1,273.4 MB` (SARI) |
| **`LightGBM` (`lgbm_quantile`)** | **MIT** | Yes — **Co-primary tabular model (#1 ARM SARI)** | CPU-only (<10s WHO; minutes US) |
| **`statsforecast` (`AutoETS` / `Harmonic ARIMAX`)** | **Apache-2.0** | Yes — Auditable classical comparator | CPU-only |
| **`google/timesfm-3.0-pytorch`** | **Google TimesFM 3.0 Non-Commercial License v1.0** | **No** — Academic/research benchmarking only unless separately licensed | `266.4s / 1,564.5 MB` (US `+Env+ED`), `38.2s / 1,327.2 MB` (SARI `+Env`) |
| **CDC FluSight Ensemble** | Public Domain (US CDC Hub) | Reference benchmark only (US only) | Published weekly |

> **Important:** Do **not** deploy `google/timesfm-3.0-pytorch` weights in commercial or routine non-research operational pipelines without confirming compliance with Google's TimesFM 3.0 Non-Commercial License v1.0. For Armenia's NCDC and comparable public-health agencies, we recommend the fully permissive **Apache-2.0 / MIT stack**: `Chronos-2` + `LightGBM` + online per-region ACI.

---

## Data Sources & Ethical Governance

- **100% public, aggregated surveillance data — Zero IRB required.**
- **Tier 1 (US):** CDC NHSN influenza hospital admissions, CDC NSSP respiratory ED visit %, and `cdcepi/FluSight-forecast-hub` ensemble forecasts & Hubverse `as_of` snapshots.
- **Tier 2 (Armenia & WHO Europe):** WHO FluID (`VIW_FID_EPI`) SARI/ILI counts and WHO FluNet (`VIW_FNT`) specimens/positivity for `ARM`, `GEO`, `BGR`, `ROU`, `EST`, `POL`, `LTU`.
- **Environmental covariates:** Open-Meteo Historical Weather (ERA5) and Open-Meteo Air Quality (Copernicus CAMS), aggregated to population-weighted weekly summaries across 172 cities.
- **Known gap transparency:** US Census urban/rural API endpoints returned HTTP 403 WAF blocks during ingestion; `urban_pct` is explicitly left `NaN` (no fabrication), and FiveThirtyEight's state `urban_index` is stored alongside population quartiles.

---

## Repository Structure

```text
respi-tsfm-bench/
├── configs/                # city weights (172 cities), holiday calendars, region metadata
├── data/
│   ├── raw/                # untouched downloads (gitignored)
│   └── processed/          # aligned weekly Parquet tables (gitignored)
├── src/
│   ├── data/               # WHO/CDC/Open-Meteo audit, ingestion & panel builders
│   ├── eval/               # Decile-WIS, MASE, coverage, evaluation-only phases, splits
│   ├── models/             # baselines, LightGBM, TimesFM 2.5/3.0, Chronos-2, ACI
│   └── analysis/           # Gate 4, backfill, DM/Wilcoxon/BH-FDR, error dossier, figures
├── notebooks/              # Kaggle T4 GPU runner notebooks (Phase 4 & Phase 5 backfill)
├── results/
│   ├── predictions/        # 62 validated Parquet files + tsfm_runtime_metrics.csv
│   ├── aci/                # calibrated ACI forecast Parquets
│   ├── backfill/           # 2025–2026 real-time as_of forecast Parquets
│   ├── tables/             # Markdown/LaTeX/CSV tables & clinical error dossier
│   └── figures/            # 5 publication figures (vector PDF + 300-DPI PNG)
├── manuscript/
│   ├── manuscript_draft.md      # 6–8 page IMRaD draft grounded in verified CSV outputs
│   ├── tables_latex.tex         # consolidated booktabs LaTeX tables (1, 2A, 2B, S1, S2)
│   └── SUBMISSION_CHECKLIST.md  # citation checks, Zenodo/medRxiv, journals & waivers
├── tests/                  # automated leakage, metric, ACI, stats & release tests
├── run_all_analysis.py     # one-command reproduction script
├── CITATION.cff            # CFF 1.2.0 metadata for GitHub + Zenodo DOI minting
├── LICENSE                 # Apache License 2.0 (repository code)
└── requirements.txt
```

## Citation

See [CITATION.cff](CITATION.cff) or cite the archived v1.0.0 release via Zenodo: [https://doi.org/10.5281/zenodo.25499040](https://doi.org/10.5281/zenodo.25499040).
