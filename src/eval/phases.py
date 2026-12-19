"""EVALUATION-ONLY epidemic phase labels, FluSight rate-change bins, and population quartiles.

WARNING: Functions in this module inspect full-season outcomes ex-post (e.g., season peak
week and summer baseline thresholds). They are STRICTLY for evaluation stratification and
reporting — NEVER pass outputs of this module as features or inputs to any forecasting model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PHASE_BASELINE = "inter_epidemic_baseline"
PHASE_ONSET = "onset_acceleration"
PHASE_PEAK = "peak_window"
PHASE_DECLINE = "post_peak_decline"
PHASE_MISSING = "missing"

ALL_PHASES = (PHASE_BASELINE, PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE, PHASE_MISSING)

# Official CDC FluSight 2023–2025 horizon-specific rate-change thresholds (per 100k pop)
# Keys are benchmark 1-based horizon h in {1, 2, 3, 4} (corresponding to FluSight h=0..3).
FLUSIGHT_RATE_THRESHOLDS: dict[int, tuple[float, float]] = {
    1: (0.3, 1.7),  # (stable_abs, large_abs)
    2: (0.5, 3.0),
    3: (0.7, 4.0),
    4: (1.0, 5.0),
}
FLUSIGHT_MIN_COUNT_CHANGE = 10.0


def assign_respiratory_season(epiweek: pd.Series | np.ndarray) -> pd.Series:
    """Assign standard CDC/WHO respiratory season 'YYYY-(YYYY+1)' (epiweek >= 40 starts new season)."""
    ew = pd.Series(epiweek).astype(int)
    yr = ew // 100
    wk = ew % 100
    start_yr = np.where(wk >= 40, yr, yr - 1)
    return pd.Series([f"{sy}-{sy + 1}" for sy in start_yr], index=ew.index, dtype="object")


def _compute_region_threshold(grp: pd.DataFrame, target_col: str) -> float:
    """Compute objective off-season MEM-inspired threshold: median + 1.645 * (1.4826 * MAD)."""
    wk = grp["epiweek"].astype(int) % 100
    y = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=float)
    summer_mask = (wk >= 21) & (wk <= 39) & np.isfinite(y)
    if summer_mask.sum() >= 8:
        ref = y[summer_mask]
    else:
        finite = y[np.isfinite(y)]
        if finite.size == 0:
            return float("nan")
        cutoff = np.quantile(finite, 0.40)
        ref = finite[finite <= cutoff]
        if ref.size == 0:
            ref = finite

    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    if mad > 0.0:
        sigma = 1.4826 * mad
    else:
        sigma = float(np.std(ref, ddof=1)) if ref.size > 1 else 0.0
    return med + 1.645 * sigma


def label_epidemic_phases(
    panel_df: pd.DataFrame,
    target_col: str,
    *,
    growth_threshold: float = 0.25,
    peak_half_window: int = 2,
    peak_floor_frac: float = 0.15,
) -> pd.DataFrame:
    """Assign objective 4-phase epidemic labels per (region, season) — EVALUATION ONLY."""
    required = {"region", "epiweek", "week_end", target_col}
    missing = required - set(panel_df.columns)
    if missing:
        raise ValueError(f"panel_df missing required columns: {sorted(missing)}")

    df = panel_df.copy()
    df["week_end"] = pd.to_datetime(df["week_end"])
    df["season"] = assign_respiratory_season(df["epiweek"])
    df = df.sort_values(["region", "week_end"]).reset_index(drop=True)

    region_thresholds = {
        reg: _compute_region_threshold(grp, target_col)
        for reg, grp in df.groupby("region", sort=False)
    }

    phases = np.full(len(df), PHASE_MISSING, dtype=object)
    peak_dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    used_thresholds = np.full(len(df), np.nan, dtype=float)

    for (reg, _season), idx in df.groupby(["region", "season"], sort=False).groups.items():
        pos_idx = np.asarray(idx)
        y = pd.to_numeric(df.loc[pos_idx, target_col], errors="coerce").to_numpy(dtype=float)
        wends = df.loc[pos_idx, "week_end"].to_numpy()
        base_thr = region_thresholds[reg]

        finite_mask = np.isfinite(y)
        if not finite_mask.any():
            continue

        # Identify season peak strictly over finite observations
        y_for_max = np.where(finite_mask, y, -np.inf)
        peak_pos = int(np.argmax(y_for_max))
        peak_val = float(y[peak_pos])

        if not np.isfinite(base_thr):
            thr = peak_floor_frac * max(peak_val, 0.0)
        else:
            thr = max(base_thr, peak_floor_frac * max(peak_val, 0.0))

        used_thresholds[pos_idx] = thr
        peak_dates.iloc[pos_idx] = pd.Timestamp(wends[peak_pos])

        if peak_val <= 0.0 or peak_val <= thr:
            phases[pos_idx[finite_mask]] = PHASE_BASELINE
            continue

        for k in range(len(pos_idx)):
            if not np.isfinite(y[k]):
                phases[pos_idx[k]] = PHASE_MISSING
            elif abs(k - peak_pos) <= peak_half_window:
                phases[pos_idx[k]] = PHASE_PEAK
            elif k < peak_pos - peak_half_window:
                if y[k] >= thr and k >= 2 and np.isfinite(y[k - 2]):
                    denom = max(float(y[k - 2]), 1e-6)
                    growth_2w = (float(y[k]) - float(y[k - 2])) / denom
                    phases[pos_idx[k]] = PHASE_ONSET if growth_2w >= growth_threshold else PHASE_BASELINE
                else:
                    phases[pos_idx[k]] = PHASE_BASELINE
            else:
                phases[pos_idx[k]] = PHASE_DECLINE if y[k] >= thr else PHASE_BASELINE

    df["epi_phase"] = phases
    df["season_peak_week_end"] = peak_dates
    df["epi_threshold"] = used_thresholds
    return df


def label_flusight_rate_change(
    y_origin: np.ndarray | pd.Series,
    y_target: np.ndarray | pd.Series,
    pop: np.ndarray | pd.Series,
    horizon: np.ndarray | pd.Series,
) -> np.ndarray:
    """Assign official CDC FluSight 5-bin weekly hospitalization rate-change labels (Supplement)."""
    y0 = np.asarray(y_origin, dtype=float)
    yt = np.asarray(y_target, dtype=float)
    p = np.asarray(pop, dtype=float)
    h = np.asarray(horizon, dtype=int)

    n = y0.shape[0]
    labels = np.full(n, "missing", dtype=object)
    for i in range(n):
        hi = int(h[i])
        if hi not in FLUSIGHT_RATE_THRESHOLDS:
            labels[i] = "out_of_range"
            continue
        if not (np.isfinite(y0[i]) and np.isfinite(yt[i]) and np.isfinite(p[i]) and p[i] > 0.0):
            labels[i] = "missing"
            continue
        count_chg = yt[i] - y0[i]
        rate_chg = 100_000.0 * count_chg / p[i]
        stable_thr, large_thr = FLUSIGHT_RATE_THRESHOLDS[hi]

        if abs(count_chg) < FLUSIGHT_MIN_COUNT_CHANGE or abs(rate_chg) < stable_thr:
            labels[i] = "stable"
        elif rate_chg >= large_thr:
            labels[i] = "large_increase"
        elif rate_chg >= stable_thr:
            labels[i] = "increase"
        elif rate_chg <= -large_thr:
            labels[i] = "large_decrease"
        else:
            labels[i] = "decrease"
    return labels


def assign_population_quartiles(
    meta_df: pd.DataFrame,
    *,
    region_col: str = "region",
    pop_col: str = "pop",
    national_codes: tuple[str, ...] = ("US",),
) -> pd.DataFrame:
    """Assign Q1 (smallest/rural) -> Q4 (largest/urban) population quartiles; national rows -> NAT."""
    out = meta_df.copy()
    is_nat = out[region_col].isin(national_codes)
    out["pop_quartile"] = "NAT"
    if (~is_nat).sum() >= 4:
        out.loc[~is_nat, "pop_quartile"] = pd.qcut(
            pd.to_numeric(out.loc[~is_nat, pop_col], errors="coerce"),
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
        ).astype(str)
    return out
