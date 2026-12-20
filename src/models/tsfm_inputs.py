"""Zero-leakage input builders and quantile post-processing for zero-shot TSFMs.

Pure numpy/pandas module (NO torch, timesfm, or chronos imports) so CPU tests can
verify exact shapes, channel ordering, and future-corruption leakage invariance
without downloading GPU weights.

Verified API contracts (timesfm==3.0.2, chronos-forecasting>=2.0.0):
  - TimesFM 2.5 (`TimesFM_2p5_200M_torch`): list of 1D float32 arrays `(T_r,)`.
  - TimesFM 3.0 (`TimesFM3Forecaster`):
      contexts: list of 1D float32 arrays `(T_r,)`
      past_only_covariates: list of 2D float32 arrays `(C_past, T_r)` (channels-first!)
      past_future_covariates: list of 2D float32 arrays `(C_pf, T_r + H)` (channels-first!)
  - Chronos-2 (`Chronos2Pipeline.predict_df`):
      ONE origin_date per call (prevents cross-item attention from leaking future origins).
      context_df: ["region", "week_end", "target", ...past_only..., ...known_future...]
      future_df:  None (univariate) or ["region", "week_end", ...known_future...] ONLY.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.eval.metrics import enforce_valid_quantiles
from src.eval.splits import ALL_HORIZONS, OriginSlice

TSFM_ENV_PAST_COLS: tuple[str, ...] = (
    "temp_mean",
    "temp_min",
    "rh_mean",
    "pm25_mean",
    "pm25_max",
    "pm25_extreme_days",
    "no2_mean",
    "o3_mean",
    "aq_is_missing",
)
TSFM_ED_PAST_COLS: tuple[str, ...] = (
    "ed_pct",
    "ed_is_missing",
)
TSFM_KNOWN_FUTURE_COLS: tuple[str, ...] = (
    "sin_epiweek",
    "cos_epiweek",
    "is_holiday",
)

VALID_COVARIATE_SETS = ("univariate", "env_holiday", "env_holiday_ed")


def get_past_only_cols(covariate_set: str) -> tuple[str, ...]:
    if covariate_set not in VALID_COVARIATE_SETS:
        raise ValueError(f"Unknown covariate_set: {covariate_set!r}")
    if covariate_set == "univariate":
        return ()
    if covariate_set == "env_holiday":
        return TSFM_ENV_PAST_COLS
    return TSFM_ENV_PAST_COLS + TSFM_ED_PAST_COLS


def get_known_future_cols(covariate_set: str) -> tuple[str, ...]:
    if covariate_set not in VALID_COVARIATE_SETS:
        raise ValueError(f"Unknown covariate_set: {covariate_set!r}")
    if covariate_set == "univariate":
        return ()
    return TSFM_KNOWN_FUTURE_COLS


def _causal_fill_numeric(series: pd.Series) -> np.ndarray:
    """Strictly causal fill inside <= origin_date: internal linear interp, ffill tail, 0.0 fallback."""
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    if s.isna().all():
        return np.zeros(len(s), dtype=np.float32)
    s = s.interpolate(method="linear", limit_area="inside").ffill().fillna(0.0)
    return s.to_numpy(dtype=np.float32)


def _extract_causal_region_series(
    grp: pd.DataFrame,
    target_col: str,
    *,
    min_obs: int = 8,
) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Trim leading NaNs prior to first finite target obs <= origin_date; require >= min_obs finite."""
    g = grp.sort_values("week_end").reset_index(drop=True)
    y_raw = pd.to_numeric(g[target_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(y_raw))
    if finite_idx.size < min_obs:
        return None
    start = int(finite_idx[0])
    sub = g.iloc[start:].copy().reset_index(drop=True)
    y_vec = pd.to_numeric(sub[target_col], errors="coerce").astype("float64")
    # Internal interpolation + causal ffill only (never looks past origin_date).
    y_vec = y_vec.interpolate(method="linear", limit_area="inside").ffill().fillna(0.0)
    return sub, y_vec.to_numpy(dtype=np.float32)


def build_timesfm25_inputs(
    origin_slice: OriginSlice,
    *,
    target_col: str,
    min_obs: int = 8,
) -> tuple[list[str], list[np.ndarray]]:
    """Build univariate 1D float32 context lists for TimesFM 2.5 (`TimesFM_2p5_200M_torch`)."""
    regions: list[str] = []
    contexts: list[np.ndarray] = []
    for reg, grp in origin_slice.history_df.groupby("region", sort=True):
        extracted = _extract_causal_region_series(grp, target_col, min_obs=min_obs)
        if extracted is None:
            continue
        _, y_ctx = extracted
        regions.append(str(reg))
        contexts.append(y_ctx)
    return regions, contexts


def build_timesfm3_inputs(
    origin_slice: OriginSlice,
    *,
    target_col: str,
    covariate_set: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    min_obs: int = 8,
) -> tuple[list[str], list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Build channels-first inputs for TimesFM 3.0 (`TimesFM3Forecaster.predict_batch`).

    Returns:
        (regions, contexts, past_only_list, past_future_list)
        - contexts[i]: float32 shape (T_r,)
        - past_only_list[i]: float32 shape (C_past, T_r) or None (univariate)
        - past_future_list[i]: float32 shape (C_pf, T_r + H) or None (univariate)
    """
    past_cols = get_past_only_cols(covariate_set)
    pf_cols = get_known_future_cols(covariate_set)
    horizon_list = tuple(int(h) for h in horizons)
    h_len = len(horizon_list)

    fut_by_reg = {
        str(reg): g.sort_values("horizon").reset_index(drop=True)
        for reg, g in origin_slice.future_known_df.groupby("region", sort=False)
    }

    regions: list[str] = []
    contexts: list[np.ndarray] = []
    po_list: list[np.ndarray] = []
    pf_list: list[np.ndarray] = []

    for reg, grp in origin_slice.history_df.groupby("region", sort=True):
        reg_str = str(reg)
        extracted = _extract_causal_region_series(grp, target_col, min_obs=min_obs)
        if extracted is None:
            continue
        sub, y_ctx = extracted
        t_len = int(len(y_ctx))

        if past_cols:
            po_rows = []
            for col in past_cols:
                if col in sub.columns:
                    po_rows.append(_causal_fill_numeric(sub[col]))
                else:
                    po_rows.append(np.zeros(t_len, dtype=np.float32))
            po_arr = np.stack(po_rows, axis=0).astype(np.float32)
            assert po_arr.shape == (len(past_cols), t_len)
            assert np.isfinite(po_arr).all()
            po_list.append(po_arr)

        if pf_cols:
            if reg_str not in fut_by_reg:
                continue
            f_reg = fut_by_reg[reg_str]
            f_reg = f_reg.loc[f_reg["horizon"].isin(horizon_list)].sort_values("horizon")
            if len(f_reg) != h_len:
                raise ValueError(f"Expected {h_len} future rows for {reg_str}, got {len(f_reg)}")
            pf_rows = []
            for col in pf_cols:
                hist_vals = _causal_fill_numeric(sub[col]) if col in sub.columns else np.zeros(t_len, dtype=np.float32)
                fut_vals = pd.to_numeric(f_reg[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                pf_rows.append(np.concatenate([hist_vals, fut_vals], axis=0))
            pf_arr = np.stack(pf_rows, axis=0).astype(np.float32)
            assert pf_arr.shape == (len(pf_cols), t_len + h_len)
            assert np.isfinite(pf_arr).all()
            pf_list.append(pf_arr)

        regions.append(reg_str)
        contexts.append(y_ctx)

    return (
        regions,
        contexts,
        po_list if past_cols else None,
        pf_list if pf_cols else None,
    )


def build_chronos2_inputs(
    origin_slice: OriginSlice,
    *,
    target_col: str,
    covariate_set: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    min_obs: int = 8,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame | None]:
    """Build single-origin DataFrames for Chronos-2 (`Chronos2Pipeline.predict_df`).

    STRICTLY single-origin: callers MUST invoke `pipeline.predict_df` one origin_date
    at a time so Chronos-2's group/cross-item attention never attends across origins.
    """
    past_cols = get_past_only_cols(covariate_set)
    pf_cols = get_known_future_cols(covariate_set)
    horizon_list = tuple(int(h) for h in horizons)

    ctx_frames: list[pd.DataFrame] = []
    regions: list[str] = []

    for reg, grp in origin_slice.history_df.groupby("region", sort=True):
        reg_str = str(reg)
        extracted = _extract_causal_region_series(grp, target_col, min_obs=min_obs)
        if extracted is None:
            continue
        sub, y_ctx = extracted
        rec = pd.DataFrame(
            {
                "region": reg_str,
                "week_end": pd.to_datetime(sub["week_end"]).to_numpy(),
                "target": y_ctx.astype(np.float32),
            }
        )
        for col in past_cols:
            rec[col] = _causal_fill_numeric(sub[col]) if col in sub.columns else np.zeros(len(sub), dtype=np.float32)
        for col in pf_cols:
            rec[col] = _causal_fill_numeric(sub[col]) if col in sub.columns else np.zeros(len(sub), dtype=np.float32)
        ctx_frames.append(rec)
        regions.append(reg_str)

    if not ctx_frames:
        return [], pd.DataFrame(columns=["region", "week_end", "target", *past_cols, *pf_cols]), None

    context_df = pd.concat(ctx_frames, ignore_index=True)

    if not pf_cols:
        return regions, context_df, None

    fut = origin_slice.future_known_df
    fut = fut.loc[fut["region"].isin(regions) & fut["horizon"].isin(horizon_list)].sort_values(["region", "horizon"])
    fut_cols = ["region", "week_end", *pf_cols]
    future_df = fut[fut_cols].copy().reset_index(drop=True)
    future_df["week_end"] = pd.to_datetime(future_df["week_end"])
    for col in pf_cols:
        future_df[col] = pd.to_numeric(future_df[col], errors="coerce").fillna(0.0).astype(np.float32)

    # Guardrail: future_df must NEVER contain target or past-only columns
    forbidden = {"target", target_col, *past_cols}
    leaked = forbidden.intersection(future_df.columns)
    if leaked:
        raise AssertionError(f"Chronos-2 future_df contains forbidden past-only/target columns: {sorted(leaked)}")

    return regions, context_df, future_df


def postprocess_tsfm_quantiles(
    q_array: np.ndarray,
    *,
    is_rate_target: bool = False,
) -> np.ndarray:
    """Enforce non-negativity, monotonic deciles, and [0, 1] upper bound for rate targets."""
    q = enforce_valid_quantiles(np.asarray(q_array, dtype=np.float64))
    if is_rate_target:
        q = np.clip(q, 0.0, 1.0)
    return q
