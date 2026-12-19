"""Shared constants, transforms, schema validation, and atomic checkpoint helpers for baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import PREDICTION_SCHEMA_COLUMNS
from src.eval.metrics import (
    DECILE_COLS,
    compute_seasonal_naive_scale,
    enforce_valid_quantiles,
    validate_predictions_df,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_PREDICTIONS_DIR = RESULTS_DIR / "predictions"
DRY_RUN_PREDICTIONS_DIR = RESULTS_DIR / "predictions_dry_run"

US_COVARIATE_SETS: tuple[str, ...] = ("univariate", "env_holiday", "env_holiday_ed")
WHO_COVARIATE_SETS: tuple[str, ...] = ("univariate", "env_holiday")
SCARCITY_WINDOWS: tuple[int, ...] = (26, 52, 104)

ENV_PAST_COLS: tuple[str, ...] = (
    "temp_mean",
    "temp_min",
    "rh_mean",
    "pm25_mean",
    "pm25_max",
    "pm25_extreme_days",
    "no2_mean",
    "o3_mean",
)

ARIMAX_ENV_PAST_COLS: tuple[str, ...] = (
    "temp_mean",
    "temp_min",
    "rh_mean",
    "pm25_mean",
    "no2_mean",
    "o3_mean",
)

TARGET_SPECS: list[dict[str, Any]] = [
    {
        "tier": "tier1_us",
        "target_col": "admissions",
        "panel_file": "us_weekly_panel.parquet",
        "tier_arg": "US",
        "is_rate_target": False,
        "covariate_sets": US_COVARIATE_SETS,
        "run_scarcity": True,
    },
    {
        "tier": "tier2_who_sari",
        "target_col": "sari",
        "panel_file": "who_europe_armenia_panel.parquet",
        "tier_arg": "WHO",
        "is_rate_target": False,
        "covariate_sets": WHO_COVARIATE_SETS,
        "run_scarcity": False,
    },
    {
        "tier": "tier2_who_ili",
        "target_col": "ili",
        "panel_file": "who_europe_armenia_panel.parquet",
        "tier_arg": "WHO",
        "is_rate_target": False,
        "covariate_sets": WHO_COVARIATE_SETS,
        "run_scarcity": False,
    },
    {
        "tier": "tier2_who_positivity",
        "target_col": "positivity_rate",
        "panel_file": "who_europe_armenia_panel.parquet",
        "tier_arg": "WHO",
        "is_rate_target": True,
        "covariate_sets": WHO_COVARIATE_SETS,
        "run_scarcity": False,
    },
]


def count_to_log_rate(y: np.ndarray | float, pop: np.ndarray | float) -> np.ndarray:
    """Monotonic transform log1p(100_000 * max(y, 0) / pop) for pooled cross-region modeling."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(pop, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(p_arr) & (p_arr > 0.0)
    out = np.full_like(y_arr, np.nan, dtype=float)
    out[valid] = np.log1p(100_000.0 * np.maximum(y_arr[valid], 0.0) / p_arr[valid])
    return out


def log_rate_to_count(z: np.ndarray | float, pop: np.ndarray | float) -> np.ndarray:
    """Exact inverse of `count_to_log_rate`: (pop / 100_000) * expm1(max(z, 0))."""
    z_arr = np.asarray(z, dtype=float)
    p_arr = np.asarray(pop, dtype=float)
    return (p_arr / 100_000.0) * np.expm1(np.maximum(z_arr, 0.0))


def finalize_predictions_df(
    df: pd.DataFrame,
    *,
    model: str,
    tier: str,
    covariate_set: str,
    is_rate_target: bool = False,
) -> pd.DataFrame:
    """Enforce non-negativity, monotonic quantiles, exact 16-col schema, and validation."""
    out = df.copy()
    out["model"] = str(model)
    out["tier"] = str(tier)
    out["covariate_set"] = str(covariate_set)
    out["region"] = out["region"].astype(str)
    out["origin_date"] = pd.to_datetime(out["origin_date"])
    out["horizon"] = out["horizon"].astype("int64")
    out["y_true"] = pd.to_numeric(out["y_true"], errors="coerce").astype("float64")

    q_mat = out[DECILE_COLS].to_numpy(dtype=float)
    q_mat = enforce_valid_quantiles(q_mat)
    if is_rate_target:
        q_mat = np.clip(q_mat, 0.0, 1.0)
    for j, col in enumerate(DECILE_COLS):
        out[col] = q_mat[:, j].astype("float64")

    out = out[PREDICTION_SCHEMA_COLUMNS].sort_values(["origin_date", "region", "horizon"]).reset_index(drop=True)
    validate_predictions_df(out)
    return out


def checkpoint_path(
    output_dir: Path,
    *,
    tier: str,
    target_col: str,
    model: str,
    covariate_set: str,
    max_history_weeks: int | None = None,
) -> Path:
    """Deterministic Parquet checkpoint filename per (tier, target, model, covariate_set, hist)."""
    hist_suffix = f"__hist{max_history_weeks}w" if max_history_weeks is not None else ""
    prefix = f"{tier}_{target_col}" if not tier.endswith(target_col) else tier
    name = f"{prefix}__{model}__{covariate_set}{hist_suffix}.parquet"
    return Path(output_dir) / name


def save_checkpoint_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write Parquet atomically via temporary file rename to protect against interrupted runs."""
    validate_predictions_df(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)


def is_checkpoint_valid(path: Path, expected_origins: int | None = None) -> bool:
    """Return True if checkpoint exists, parses cleanly, validates schema, and covers expected origins."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return False
        validate_predictions_df(df)
        if expected_origins is not None and df["origin_date"].nunique() < expected_origins:
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def compute_region_scales(
    panel_df: pd.DataFrame,
    target_col: str,
    *,
    cutoff_date: pd.Timestamp | None = None,
    season_length: int = 52,
) -> dict[str, float]:
    """Compute per-region 52-week seasonal-naive MAE scale for MASE (strictly <= cutoff_date if set)."""
    df = panel_df.copy()
    df["week_end"] = pd.to_datetime(df["week_end"])
    if cutoff_date is not None:
        df = df.loc[df["week_end"] <= pd.Timestamp(cutoff_date)]
    scales: dict[str, float] = {}
    for reg, grp in df.sort_values(["region", "week_end"]).groupby("region", sort=True):
        scales[str(reg)] = compute_seasonal_naive_scale(grp[target_col].to_numpy(dtype=float), season_length=season_length)
    return scales
