"""Probabilistic and point evaluation metrics for respi-tsfm-bench.

Implements:
  - Exact Decile-WIS (Bracher et al., 2021) on q0.1..q0.9
  - Pinball-loss cross-check proving exact equivalence WIS = (2/9) * sum(pinball_tau)
  - Region-scaled MASE (seasonal naive lag = 52 weeks)
  - Empirical coverage & average interval width (50% interpolated / exact, 80%, 95%)
  - Valid-forecast enforcement (non-negativity + monotonic quantiles) & schema validation
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import PREDICTION_SCHEMA_COLUMNS

DECILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DECILE_COLS: list[str] = [f"q{q:.1f}" for q in DECILE_LEVELS]

# Central interval pairs (alpha, lower_idx, upper_idx) in DECILE_COLS (0..8)
_DECILE_INTERVALS: tuple[tuple[float, int, int], ...] = (
    (0.2, 0, 8),  # [q0.1, q0.9] -> 80% central interval
    (0.4, 1, 7),  # [q0.2, q0.8] -> 60% central interval
    (0.6, 2, 6),  # [q0.3, q0.7] -> 40% central interval
    (0.8, 3, 5),  # [q0.4, q0.6] -> 20% central interval
)


def enforce_valid_quantiles(q_array: np.ndarray) -> np.ndarray:
    """Enforce non-negativity (>= 0) and non-decreasing monotonicity along last axis."""
    arr = np.asarray(q_array, dtype=float)
    clipped = np.maximum(arr, 0.0)
    return np.maximum.accumulate(clipped, axis=-1)


def validate_predictions_df(
    df: pd.DataFrame,
    *,
    allow_mixed_tiers: bool = False,
) -> None:
    """Validate standardized prediction Parquet schema, quantile validity, and tier separation."""
    missing = [c for c in PREDICTION_SCHEMA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Prediction DataFrame missing required schema columns: {missing}")

    if not allow_mixed_tiers and df["tier"].nunique(dropna=True) > 1:
        raise ValueError(
            f"Refusing to pool multiple tiers in one evaluation call: "
            f"{sorted(df['tier'].dropna().unique().tolist())}. "
            "Never pool Tier 1 (US admissions) and Tier 2 (WHO sentinel/FluNet) together."
        )

    q_mat = df[DECILE_COLS].to_numpy(dtype=float)
    if np.isnan(q_mat).any():
        n_nan = int(np.isnan(q_mat).sum())
        raise ValueError(f"Prediction quantiles contain {n_nan} NaN values.")
    if not np.isfinite(q_mat).all():
        raise ValueError("Prediction quantiles contain non-finite (inf) values.")
    if (q_mat < 0.0).any():
        min_val = float(q_mat.min())
        raise ValueError(f"Prediction quantiles violate non-negativity (min={min_val}).")
    diffs = np.diff(q_mat, axis=1)
    if (diffs < -1e-12).any():
        min_diff = float(diffs.min())
        raise ValueError(f"Prediction quantiles violate monotonicity (min step={min_diff}).")


def interval_score(
    y_true: np.ndarray | pd.Series | float,
    lower: np.ndarray | pd.Series | float,
    upper: np.ndarray | pd.Series | float,
    alpha: float,
) -> np.ndarray:
    """Compute Interval Score IS_alpha(l, u; y) for central (1 - alpha) interval."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    width = u - l
    below = np.where(y < l, (2.0 / alpha) * (l - y), 0.0)
    above = np.where(y > u, (2.0 / alpha) * (y - u), 0.0)
    out = width + below + above
    invalid = ~(np.isfinite(y) & np.isfinite(l) & np.isfinite(u))
    out = np.where(invalid, np.nan, out)
    return out


def pinball_loss(
    y_true: np.ndarray | pd.Series | float,
    y_pred: np.ndarray | pd.Series | float,
    tau: float,
) -> np.ndarray:
    """Compute quantile pinball loss rho_tau(y - q)."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must lie in (0, 1), got {tau}")
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(y_pred, dtype=float)
    diff = y - q
    loss = np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)
    invalid = ~(np.isfinite(y) & np.isfinite(q))
    return np.where(invalid, np.nan, loss)


def decile_wis(
    y_true: np.ndarray | pd.Series,
    q_matrix: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Compute exact Decile-WIS (Bracher et al., 2021) for q0.1..q0.9.

    Formula (K = 4 central intervals + median, denominator K + 0.5 = 4.5):
        WIS = (1 / 4.5) * [ 0.5 * |y - q0.5| + sum_{k=1..4} (alpha_k / 2) * IS_{alpha_k}(l_k, u_k; y) ]
    """
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(q_matrix, dtype=float)
    if q.ndim != 2 or q.shape[1] != 9:
        raise ValueError(f"q_matrix must have shape (N, 9) for q0.1..q0.9, got {q.shape}")
    if y.shape[0] != q.shape[0]:
        raise ValueError(f"Length mismatch: y_true has {y.shape[0]}, q_matrix has {q.shape[0]}")

    total = 0.5 * np.abs(y - q[:, 4])
    for alpha, lo_idx, hi_idx in _DECILE_INTERVALS:
        total = total + 0.5 * alpha * interval_score(y, q[:, lo_idx], q[:, hi_idx], alpha)
    wis = total / 4.5
    invalid = ~(np.isfinite(y) & np.isfinite(q).all(axis=1))
    return np.where(invalid, np.nan, wis)


def decile_wis_via_pinball(
    y_true: np.ndarray | pd.Series,
    q_matrix: np.ndarray | pd.DataFrame,
) -> np.ndarray:
    """Exact equivalent formulation: WIS = (2 / 9) * sum_{tau in 0.1..0.9} pinball_loss(y, q_tau, tau)."""
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(q_matrix, dtype=float)
    if q.ndim != 2 or q.shape[1] != 9:
        raise ValueError(f"q_matrix must have shape (N, 9), got {q.shape}")
    if y.shape[0] != q.shape[0]:
        raise ValueError(f"Length mismatch: y_true has {y.shape[0]}, q_matrix has {q.shape[0]}")

    total = np.zeros_like(y, dtype=float)
    for j, tau in enumerate(DECILE_LEVELS):
        total = total + pinball_loss(y, q[:, j], tau)
    return (2.0 / len(DECILE_LEVELS)) * total


def compute_seasonal_naive_scale(
    y: np.ndarray | pd.Series,
    season_length: int = 52,
) -> float:
    """In-sample seasonal-naive MAE scale over valid non-NaN (y[t], y[t - season_length]) pairs."""
    arr = np.asarray(y, dtype=float)
    if arr.size <= season_length:
        return float("nan")
    curr = arr[season_length:]
    prev = arr[:-season_length]
    valid = np.isfinite(curr) & np.isfinite(prev)
    if not valid.any():
        return float("nan")
    scale = float(np.mean(np.abs(curr[valid] - prev[valid])))
    return scale if scale > 0.0 else float("nan")


def mase(
    y_true: np.ndarray | pd.Series,
    y_pred_median: np.ndarray | pd.Series,
    scale: float,
) -> float:
    """Mean Absolute Scaled Error relative to a positive finite seasonal-naive scale."""
    if not np.isfinite(scale) or scale <= 0.0:
        return float("nan")
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred_median, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(y[valid] - p[valid])) / scale)


def empirical_coverage(
    y_true: np.ndarray | pd.Series,
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
) -> float:
    """Fraction of finite observations satisfying lower <= y_true <= upper."""
    y = np.asarray(y_true, dtype=float)
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    valid = np.isfinite(y) & np.isfinite(l) & np.isfinite(u)
    if not valid.any():
        return float("nan")
    return float(np.mean((y[valid] >= l[valid]) & (y[valid] <= u[valid])))


def average_interval_width(
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
) -> float:
    """Mean width (upper - lower) over finite interval pairs."""
    l = np.asarray(lower, dtype=float)
    u = np.asarray(upper, dtype=float)
    valid = np.isfinite(l) & np.isfinite(u)
    if not valid.any():
        return float("nan")
    return float(np.mean(u[valid] - l[valid]))


def score_predictions_df(
    df: pd.DataFrame,
    *,
    scales: dict[str, float] | None = None,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Score standardized predictions DataFrame with WIS, MAE, MASE, coverage, and interval widths.

    Enforces Tier 1 / Tier 2 separation unless `tier` is explicitly included in `group_cols`.
    """
    group_cols = list(group_cols) if group_cols is not None else []
    allow_mixed = "tier" in group_cols
    validate_predictions_df(df, allow_mixed_tiers=allow_mixed)

    work = df.copy()
    q_mat = work[DECILE_COLS].to_numpy(dtype=float)
    y = work["y_true"].to_numpy(dtype=float)
    work["_wis"] = decile_wis(y, q_mat)
    work["_ae"] = np.where(np.isfinite(y), np.abs(y - q_mat[:, 4]), np.nan)
    if scales is not None:
        s_vec = work["region"].map(scales).to_numpy(dtype=float)
        work["_scaled_ae"] = np.where(
            np.isfinite(work["_ae"]) & np.isfinite(s_vec) & (s_vec > 0.0),
            work["_ae"] / s_vec,
            np.nan,
        )

    # 80% central interval is exact on decile grid: [q0.1, q0.9]
    work["_lo80"] = q_mat[:, 0]
    work["_hi80"] = q_mat[:, 8]

    # 50% interval: exact if q0.25/q0.75 exist, else linear midpoint interpolation
    has_exact_50 = ("q0.25" in work.columns) and ("q0.75" in work.columns)
    if has_exact_50:
        work["_lo50"] = pd.to_numeric(work["q0.25"], errors="coerce")
        work["_hi50"] = pd.to_numeric(work["q0.75"], errors="coerce")
        cov50_name, width50_name = "cov_50", "width_50"
    else:
        work["_lo50"] = 0.5 * (q_mat[:, 1] + q_mat[:, 2])
        work["_hi50"] = 0.5 * (q_mat[:, 5] + q_mat[:, 6])
        cov50_name, width50_name = "cov_50_interp", "width_50_interp"

    # 95% interval if supplied (e.g., ACI wrapper or full FluSight 23-quantile grid)
    has_95 = False
    if ("q0.025" in work.columns) and ("q0.975" in work.columns):
        work["_lo95"] = pd.to_numeric(work["q0.025"], errors="coerce")
        work["_hi95"] = pd.to_numeric(work["q0.975"], errors="coerce")
        has_95 = True
    elif ("lower_95" in work.columns) and ("upper_95" in work.columns):
        work["_lo95"] = pd.to_numeric(work["lower_95"], errors="coerce")
        work["_hi95"] = pd.to_numeric(work["upper_95"], errors="coerce")
        has_95 = True

    def _agg(grp: pd.DataFrame) -> dict[str, float | int]:
        yt = grp["y_true"].to_numpy(dtype=float)
        valid_n = int(np.isfinite(yt).sum())
        rec: dict[str, float | int] = {
            "n": valid_n,
            "wis": float(np.nanmean(grp["_wis"])) if valid_n > 0 else float("nan"),
            "mae": float(np.nanmean(grp["_ae"])) if valid_n > 0 else float("nan"),
        }
        if scales is not None:
            sc_vals = grp["_scaled_ae"].to_numpy(dtype=float)
            rec["mase"] = float(np.nanmean(sc_vals)) if np.isfinite(sc_vals).any() else float("nan")
        rec[cov50_name] = empirical_coverage(yt, grp["_lo50"], grp["_hi50"])
        rec[width50_name] = average_interval_width(grp["_lo50"], grp["_hi50"])
        rec["cov_80"] = empirical_coverage(yt, grp["_lo80"], grp["_hi80"])
        rec["width_80"] = average_interval_width(grp["_lo80"], grp["_hi80"])
        if has_95:
            rec["cov_95"] = empirical_coverage(yt, grp["_lo95"], grp["_hi95"])
            rec["width_95"] = average_interval_width(grp["_lo95"], grp["_hi95"])
        return rec

    if not group_cols:
        return pd.DataFrame([_agg(work)])

    rows = []
    for keys, grp in work.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec.update(_agg(grp))
        rows.append(rec)
    return pd.DataFrame(rows)
