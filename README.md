# respi-tsfm-bench

A reproducible public-health forecasting benchmark comparing native-covariate time-series foundation models (**TimesFM 3.0**, **Chronos-2**) and legacy univariate foundation models (**TimesFM 2.5**) against strong classical and tabular baselines (**Seasonal Naive**, **AutoETS**, **ARIMAX**, **Global LightGBM Quantile**, **CDC FluSight Ensemble**) for population-level respiratory surveillance.

## Research Questions

1. **Overall & Turning Points**: Do zero-shot multivariate foundation models outperform classical/tabular baselines on 1–4 week (primary) and 5–8 week (secondary) respiratory forecasts — especially during epidemic onset and peak ± 2 weeks?
2. **Covariate Value**: Does adding population-weighted environmental covariates (weather, PM2.5, NO2, O3, holidays) and leading health-system signals (ED visits) improve probabilistic accuracy?
3. **Low-Data Transfer & Practical Deployment**: Where is the training-history crossover (26w / 52w / 104w+) where zero-shot foundation models beat LightGBM, how well do they transfer to Armenia's WHO sentinel surveillance data, and what are the real-world licensing/deployment implications?

## Repository Structure

```text
respi-tsfm-bench/
├── configs/          # city weights, holiday calendars, model configs
├── data/
│   ├── raw/          # untouched downloads (gitignored)
│   └── processed/    # clean weekly Parquet tables (gitignored)
├── src/
│   ├── data/         # download & alignment scripts
│   ├── eval/         # WIS, MASE, coverage, phase labels, leakage tests
│   ├── models/       # baselines, LightGBM, TimesFM, Chronos-2, ACI
│   └── analysis/     # tables, statistical tests, figure scripts
├── notebooks/        # Colab GPU runner notebooks (TimesFM 3.0 & Chronos-2)
├── results/          # saved prediction Parquet files & figures
├── tests/            # unit tests (leakage + metric verification)
├── .env.example      # HF_TOKEN, DELPHI_EPIDATA_KEY (real .env gitignored)
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

## Setup

Target Python version is **3.11+** (compatible with Python 3.10.12 locally).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
pytest -v tests/
```

## External Accounts & Keys

Configure these before GPU modeling and real-time backfill phases:

1. **Google Colab / Kaggle** (free T4 GPU) for TimesFM and Chronos-2 inference notebooks.
2. **Hugging Face token (`HF_TOKEN`)** in `.env` after accepting the non-commercial research license for `google/timesfm-3.0-pytorch` (`amazon/chronos-2` is Apache-2.0).
3. **CMU Delphi Epidata API key (`DELPHI_EPIDATA_KEY`)** in `.env` for Phase 5 historical `as_of` backfill testing.

## Core Scientific Guardrails

- **100% public data / Zero IRB**.
- **Zero future leakage**: dynamic covariates and targets strictly `<= origin_date`; only deterministic calendar features and holidays as known-future covariates, enforced via automated `pytest` corruption tests.
- **No silent NaN imputation**: strict Sunday–Saturday epiweeks with explicit missingness masks.
- **Standardized prediction schema**:
  `[model, tier, covariate_set, region, origin_date, horizon, q0.1, q0.2, q0.3, q0.4, q0.5, q0.6, q0.7, q0.8, q0.9, y_true]`
- **Valid forecasts only**: non-negative (`>= 0`) and monotonic quantiles (`np.maximum.accumulate`).
- **Contamination discipline**: retrospective seasons (2023–2026) strictly separated from post-release prospective holdout (Oct 2026 – Feb/Mar 2027).
- **Target separation**: Tier 1 (US hospital admissions) and Tier 2 (WHO sentinel SARI/ILI & FluNet positivity) are never pooled in the same aggregate metric table.
- **Mandatory baseline gate**: CPU baselines must pass tests and LightGBM must beat Seasonal Naive on US states before GPU foundation models run.
