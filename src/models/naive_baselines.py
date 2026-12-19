"""Naive probabilistic baselines: Seasonal Naive (52w lag) and Flat Persistence (FluSight-style).

Strictly causal: uses ONLY observations where `week_end <= origin_date` via `slice_origin_window`.
Empirical uncertainty bands are constructed from symmetrized historical residual differences.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.eval.metrics import DECILE_COLS, DECILE_LEVELS, enforce_valid_quantiles
from src.eval.splits import ALL_HORIZONS, _load_holiday_lookup, extract_evaluation_targets, slice_origin_window
from src.models.common import finalize_predictions_df


def _symmetrized_diffs(y: np.ndarray, lag: int, min_pairs: int) -> np.ndarray | None:
    if y.size <= lag:
        return None
    diffs = y[lag:] - y[:-lag]
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < min_pairs:
        return None
    return np.concatenate([diffs, -diffs])


def _empirical_deciles_around(center: float, sym_diffs: np.ndarray, is_rate_target: bool) -> np.ndarray:
    q = center + np.quantile(sym_diffs, DECILE_LEVELS)
    q = enforce_valid_quantiles(q[None, :])[0]
    if is_rate_target:
        q = np.clip(q, 0.0, 1.0)
    return q


def run_seasonal_naive(
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    *,
    tier: str,
    target_col: str,
    tier_arg: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    is_rate_target: bool = False,
) -> pd.DataFrame:
    """52-week Seasonal Naive with symmetrized historical 52-week difference deciles."""
    horizon_list = tuple(int(h) for h in horizons)
    hol_lookup = _load_holiday_lookup()
    pred_rows: list[dict] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(
            panel_df,
            orig_ts,
            tier=tier_arg,
            horizons=horizon_list,
            holiday_lookup=hol_lookup,
        )
        for reg, grp in slc.history_df.groupby("region", sort=True):
            y = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=float)
            wends = grp["week_end"].to_numpy()
            finite_idx = np.flatnonzero(np.isfinite(y))
            if finite_idx.size == 0:
                continue
            y_last = float(y[finite_idx[-1]])
            date_to_val = {pd.Timestamp(wends[i]): float(y[i]) for i in finite_idx}

            sym_52 = _symmetrized_diffs(y, lag=52, min_pairs=8)
            sym_1 = _symmetrized_diffs(y, lag=1, min_pairs=4)

            for h in horizon_list:
                ref_date = orig_ts + pd.Timedelta(days=7 * (h - 52))
                center = date_to_val.get(ref_date, y_last)
                if sym_52 is not None:
                    sym = sym_52
                elif sym_1 is not None:
                    sym = sym_1 * np.sqrt(float(h))
                else:
                    sym = np.array([0.0])
                q = _empirical_deciles_around(center, sym, is_rate_target)
                rec = {"region": reg, "origin_date": orig_ts, "horizon": h}
                for j, col in enumerate(DECILE_COLS):
                    rec[col] = float(q[j])
                pred_rows.append(rec)

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], target_col, horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model="seasonal_naive_52w",
        tier=tier,
        covariate_set="univariate",
        is_rate_target=is_rate_target,
    )


def run_flat_persistence(
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    *,
    tier: str,
    target_col: str,
    tier_arg: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    is_rate_target: bool = False,
) -> pd.DataFrame:
    """Flat persistence baseline matching CDC FluSight-baseline (random-walk symmetrized diffs)."""
    horizon_list = tuple(int(h) for h in horizons)
    hol_lookup = _load_holiday_lookup()
    pred_rows: list[dict] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(
            panel_df,
            orig_ts,
            tier=tier_arg,
            horizons=horizon_list,
            holiday_lookup=hol_lookup,
        )
        for reg, grp in slc.history_df.groupby("region", sort=True):
            y = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=float)
            finite_idx = np.flatnonzero(np.isfinite(y))
            if finite_idx.size == 0:
                continue
            y_last = float(y[finite_idx[-1]])
            sym_1 = _symmetrized_diffs(y, lag=1, min_pairs=4)

            for h in horizon_list:
                sym_h = _symmetrized_diffs(y, lag=h, min_pairs=6)
                if sym_h is not None:
                    sym = sym_h
                elif sym_1 is not None:
                    sym = sym_1 * np.sqrt(float(h))
                else:
                    sym = np.array([0.0])
                q = _empirical_deciles_around(y_last, sym, is_rate_target)
                rec = {"region": reg, "origin_date": orig_ts, "horizon": h}
                for j, col in enumerate(DECILE_COLS):
                    rec[col] = float(q[j])
                pred_rows.append(rec)

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], target_col, horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model="flat_persistence",
        tier=tier,
        covariate_set="univariate",
        is_rate_target=is_rate_target,
    )
