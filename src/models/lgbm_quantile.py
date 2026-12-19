"""Global pooled LightGBM Quantile Regression across multi-horizon targets.

Features strictly respect zero future leakage:
  - Target lags (0, 1, 2, 3, 4, 8, 52w), 4w rolling mean/slope, 2w/4w growth, missingness mask.
  - Past-only dynamic covariates (env/AQ, ED visits) strictly <= origin_date / pseudo-origin t.
  - Known-future deterministic calendar (sin/cos epiweek) and holiday flags at target week t+h.
  - Multi-horizon pooled design with `horizon` as an explicit numeric feature.
  - Native LightGBM NaN handling (zero silent NaN imputation).
"""

from __future__ import annotations

from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.eval.metrics import DECILE_COLS, DECILE_LEVELS, enforce_valid_quantiles
from src.eval.splits import (
    ALL_HORIZONS,
    OriginSlice,
    _load_holiday_lookup,
    extract_evaluation_targets,
    slice_origin_window,
)
from src.models.common import (
    ENV_PAST_COLS,
    count_to_log_rate,
    finalize_predictions_df,
    log_rate_to_count,
)

LGBM_PARAMS = {
    "objective": "quantile",
    "n_estimators": 200,
    "max_depth": 5,
    "max_bin": 63,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}


def _rolling_slope_4w(series: pd.Series) -> pd.Series:
    """Ordinary least-squares slope over trailing 4-week window [t-3, t-2, t-1, t]."""
    def _slope(arr: np.ndarray) -> float:
        mask = np.isfinite(arr)
        if mask.sum() < 2:
            return float("nan")
        x = np.arange(len(arr), dtype=float)[mask]
        y = arr[mask]
        xm = x - x.mean()
        denom = float(np.sum(xm * xm))
        return float(np.sum(xm * (y - y.mean())) / denom) if denom > 0.0 else float("nan")

    return series.rolling(4, min_periods=2).apply(_slope, raw=True)


def build_lgbm_origin_features(
    origin_slice: OriginSlice,
    *,
    target_col: str,
    covariate_set: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    is_rate_target: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, list[str]]:
    """Build strictly causal training (X_train, y_train) and inference (X_pred, pred_meta) frames.

    Operates EXCLUSIVELY on `origin_slice.history_df` and `origin_slice.future_known_df`.
    """
    if covariate_set not in ("univariate", "env_holiday", "env_holiday_ed"):
        raise ValueError(f"Unknown covariate_set: {covariate_set!r}")

    horizon_list = tuple(int(h) for h in horizons)
    hist = origin_slice.history_df.sort_values(["region", "week_end"]).copy()
    regions = sorted(hist["region"].unique().tolist())

    # Target transform (monotonic -> quantile equivariant)
    raw_y = pd.to_numeric(hist[target_col], errors="coerce").to_numpy(dtype=float)
    if is_rate_target:
        hist["_z"] = np.clip(raw_y, 0.0, 1.0)
    else:
        hist["_z"] = count_to_log_rate(raw_y, hist["pop"].to_numpy(dtype=float))

    hist["y_is_missing"] = (~np.isfinite(raw_y)).astype(float)

    g = hist.groupby("region", sort=False)
    for lag in (0, 1, 2, 3, 4, 8, 52):
        hist[f"z_lag{lag}"] = g["_z"].shift(lag)

    hist["z_roll4_mean"] = g["_z"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    hist["z_roll4_slope"] = g["_z"].transform(_rolling_slope_4w)
    hist["z_growth_2w"] = hist["z_lag0"] - hist["z_lag2"]
    hist["z_growth_4w"] = hist["z_lag0"] - hist["z_lag4"]

    hist["origin_sin_epiweek"] = hist["sin_epiweek"].astype(float)
    hist["origin_cos_epiweek"] = hist["cos_epiweek"].astype(float)
    hist["region_cat"] = pd.Categorical(hist["region"], categories=regions)

    base_feature_cols = [
        "z_lag0",
        "z_lag1",
        "z_lag2",
        "z_lag3",
        "z_lag4",
        "z_lag8",
        "z_lag52",
        "z_roll4_mean",
        "z_roll4_slope",
        "z_growth_2w",
        "z_growth_4w",
        "y_is_missing",
        "log_pop",
        "origin_sin_epiweek",
        "origin_cos_epiweek",
        "region_cat",
    ]

    include_env = covariate_set in ("env_holiday", "env_holiday_ed")
    include_ed = covariate_set == "env_holiday_ed"

    if include_env:
        for col in ENV_PAST_COLS:
            if col in hist.columns:
                hist[col] = pd.to_numeric(hist[col], errors="coerce")
                hist[f"{col}_lag1"] = g[col].shift(1)
                hist[f"{col}_lag2"] = g[col].shift(2)
                base_feature_cols.extend([col, f"{col}_lag1", f"{col}_lag2"])
        if "aq_is_missing" in hist.columns:
            hist["aq_is_missing"] = pd.to_numeric(hist["aq_is_missing"], errors="coerce")
            base_feature_cols.append("aq_is_missing")
        if "is_holiday" in hist.columns:
            hist["origin_is_holiday"] = pd.to_numeric(hist["is_holiday"], errors="coerce")
            base_feature_cols.append("origin_is_holiday")

    if include_ed and "ed_pct" in hist.columns:
        hist["ed_pct"] = pd.to_numeric(hist["ed_pct"], errors="coerce")
        hist["ed_pct_lag1"] = g["ed_pct"].shift(1)
        hist["ed_pct_lag2"] = g["ed_pct"].shift(2)
        hist["ed_growth_2w"] = hist["ed_pct"] - hist["ed_pct_lag2"]
        base_feature_cols.extend(["ed_pct", "ed_pct_lag1", "ed_pct_lag2", "ed_growth_2w"])
        if "ed_is_missing" in hist.columns:
            hist["ed_is_missing"] = pd.to_numeric(hist["ed_is_missing"], errors="coerce")
            base_feature_cols.append("ed_is_missing")

    # Build multi-horizon training set strictly inside history_df (t + h <= origin_date).
    feature_cols = base_feature_cols + ["horizon", "target_sin_epiweek", "target_cos_epiweek"]
    if include_env:
        feature_cols.append("target_is_holiday")

    train_parts: list[pd.DataFrame] = []
    for h in horizon_list:
        part = hist[base_feature_cols].copy()
        part["horizon"] = float(h)
        part["target_sin_epiweek"] = g["sin_epiweek"].shift(-h)
        part["target_cos_epiweek"] = g["cos_epiweek"].shift(-h)
        if include_env:
            part["target_is_holiday"] = pd.to_numeric(g["is_holiday"].shift(-h), errors="coerce")
        part["_y_target"] = g["_z"].shift(-h)
        part = part.loc[np.isfinite(part["_y_target"])]
        if not part.empty:
            train_parts.append(part)

    if train_parts:
        train_all = pd.concat(train_parts, ignore_index=True)
        X_train = train_all[feature_cols].copy()
        X_train["region_cat"] = pd.Categorical(X_train["region_cat"], categories=regions)
        y_train = train_all["_y_target"].to_numpy(dtype=float)
    else:
        X_train = pd.DataFrame(columns=feature_cols)
        y_train = np.array([], dtype=float)

    # Inference rows: latest snapshot (week_end == origin_date, or last row per region <= origin_date)
    latest_per_reg = hist.groupby("region", sort=True, as_index=False).tail(1).copy()
    latest_per_reg = latest_per_reg.set_index("region")

    pred_rows = []
    fut = origin_slice.future_known_df.sort_values(["region", "horizon"]).copy()
    for r in fut.itertuples(index=False):
        if r.region not in latest_per_reg.index:
            continue
        base_vals = latest_per_reg.loc[r.region, base_feature_cols].to_dict()
        base_vals["horizon"] = float(r.horizon)
        base_vals["target_sin_epiweek"] = float(r.sin_epiweek)
        base_vals["target_cos_epiweek"] = float(r.cos_epiweek)
        if include_env:
            base_vals["target_is_holiday"] = float(r.is_holiday)
        base_vals["_region"] = r.region
        base_vals["_origin_date"] = origin_slice.origin_date
        base_vals["_horizon"] = int(r.horizon)
        base_vals["_pop"] = float(r.pop)
        pred_rows.append(base_vals)

    pred_df = pd.DataFrame(pred_rows)
    X_pred = pred_df[feature_cols].copy()
    X_pred["region_cat"] = pd.Categorical(X_pred["region_cat"], categories=regions)
    pred_meta = pred_df[["_region", "_origin_date", "_horizon", "_pop"]].rename(
        columns={"_region": "region", "_origin_date": "origin_date", "_horizon": "horizon", "_pop": "pop"}
    )
    return X_train, y_train, X_pred, pred_meta, feature_cols


def run_lgbm_quantile(
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    *,
    tier: str,
    target_col: str,
    tier_arg: str,
    covariate_set: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    max_history_weeks: int | None = None,
    is_rate_target: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Global pooled multi-horizon LightGBM Quantile Regression across q0.1..q0.9."""
    horizon_list = tuple(int(h) for h in horizons)
    hol_lookup = _load_holiday_lookup()
    all_preds: list[pd.DataFrame] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(
            panel_df,
            orig_ts,
            tier=tier_arg,
            horizons=horizon_list,
            max_history_weeks=max_history_weeks,
            holiday_lookup=hol_lookup,
        )
        X_train, y_train, X_pred, pred_meta, _ = build_lgbm_origin_features(
            slc,
            target_col=target_col,
            covariate_set=covariate_set,
            horizons=horizon_list,
            is_rate_target=is_rate_target,
        )
        if X_pred.empty:
            continue

        q_pred = np.zeros((len(X_pred), len(DECILE_LEVELS)), dtype=float)
        if len(X_train) < 30:
            # Very short scarcity history fallback: empirical quantiles of observed target
            obs = y_train[np.isfinite(y_train)]
            if obs.size == 0:
                obs = np.array([0.0])
            q_pred[:] = np.quantile(obs, DECILE_LEVELS)[None, :]
        else:
            for j, tau in enumerate(DECILE_LEVELS):
                params = dict(LGBM_PARAMS)
                params["alpha"] = tau
                params["n_jobs"] = n_jobs
                model = lgb.LGBMRegressor(**params)
                model.fit(X_train, y_train, categorical_feature=["region_cat"])
                q_pred[:, j] = model.predict(X_pred)

        if is_rate_target:
            q_out = np.clip(q_pred, 0.0, 1.0)
        else:
            pop_vec = pred_meta["pop"].to_numpy(dtype=float)[:, None]
            q_out = log_rate_to_count(q_pred, pop_vec)
        q_out = enforce_valid_quantiles(q_out)

        out_orig = pred_meta[["region", "origin_date", "horizon"]].copy().reset_index(drop=True)
        for j, col in enumerate(DECILE_COLS):
            out_orig[col] = q_out[:, j]
        all_preds.append(out_orig)

    preds = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame(columns=["region", "origin_date", "horizon", *DECILE_COLS])
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], target_col, horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model="lgbm_quantile",
        tier=tier,
        covariate_set=covariate_set,
        is_rate_target=is_rate_target,
    )
