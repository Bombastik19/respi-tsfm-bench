"""Zero-leakage expanding-window rolling origins and origin slicing for respi-tsfm-bench.

Core guardrails enforced here:
  - Contamination discipline: retrospective seasons (2023–2026, max target_end_date < 2026-08-31)
    are strictly separated from the post-release prospective holdout (origin_date > 2026-08-31).
  - Zero future leakage: `slice_origin_window` strictly filters `week_end <= origin_date` for
    history and constructs `future_known_df` ONLY from deterministic calendar math and
    `configs/holidays.csv` (never inspecting panel rows where `week_end > origin_date`).
  - Target extraction (`extract_evaluation_targets`) is strictly separate and evaluation-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from epiweeks import Week

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOLIDAYS_PATH = REPO_ROOT / "configs" / "holidays.csv"

# TimesFM 3.0 release cutoff for contamination separation
TIMESFM3_RELEASE_DATE = pd.Timestamp("2026-08-31")

PRIMARY_HORIZONS: tuple[int, ...] = (1, 2, 3, 4)
SECONDARY_HORIZONS: tuple[int, ...] = (5, 6, 7, 8)
ALL_HORIZONS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)

SEASON_ORIGIN_WINDOWS: dict[str, dict[str, object]] = {
    "2023-2024": {"split": "retrospective", "start": "2023-10-07", "end": "2024-05-18"},
    "2024-2025": {"split": "retrospective", "start": "2024-10-05", "end": "2025-05-24"},
    "2025-2026": {"split": "retrospective", "start": "2025-10-04", "end": "2026-05-23"},
    "2026-2027": {"split": "prospective", "start": "2026-10-03", "end": "2027-03-27"},
}

KNOWN_FUTURE_COLS: tuple[str, ...] = ("epiweek", "week_end", "sin_epiweek", "cos_epiweek", "is_holiday")
DYNAMIC_PAST_ONLY_COLS: tuple[str, ...] = (
    "admissions",
    "ed_pct",
    "sari",
    "ili",
    "flunet_pos",
    "flunet_total",
    "positivity_rate",
    "sari_inpatients",
    "temp_mean",
    "temp_min",
    "rh_mean",
    "pm25_mean",
    "pm25_max",
    "pm25_extreme_days",
    "no2_mean",
    "o3_mean",
    "is_missing",
    "ed_is_missing",
    "env_is_missing",
    "aq_is_missing",
    "sari_is_missing",
    "ili_is_missing",
    "positivity_is_missing",
)


@dataclass(frozen=True)
class OriginSlice:
    """Leakage-free data snapshot visible to a model at a single rolling origin."""

    origin_date: pd.Timestamp
    history_df: pd.DataFrame
    future_known_df: pd.DataFrame


def _epiweek_cyclical(epiweek_series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    wk = epiweek_series.astype(int).to_numpy() % 100
    angle = 2.0 * np.pi * wk / 52.1775
    return np.sin(angle), np.cos(angle)


def _load_holiday_lookup(holidays_path: Path = DEFAULT_HOLIDAYS_PATH) -> dict[tuple[str, int], int]:
    hol_df = pd.read_csv(holidays_path)
    return {
        (str(r.region_group).strip().upper(), int(r.epiweek)): int(r.is_holiday)
        for r in hol_df.itertuples(index=False)
    }


def _holiday_region_group(region: str, tier: str) -> str:
    if tier.upper() in ("US", "TIER1", "TIER_1"):
        return "US"
    return str(region).strip().upper()


def get_rolling_origins(
    panel_df: pd.DataFrame,
    *,
    split: str = "all",
    min_history_weeks: int = 26,
    flusight_ensemble_df: pd.DataFrame | None = None,
    max_horizon: int = 8,
) -> pd.DataFrame:
    """Generate Saturday rolling origins intersected with panel availability.

    Args:
        panel_df: Weekly panel containing `week_end` (Saturday dates).
        split: One of `"retrospective"`, `"prospective"`, or `"all"`.
        min_history_weeks: Minimum weeks of panel history required prior to/at origin_date.
        flusight_ensemble_df: Optional reference ensemble DataFrame to flag `is_flusight_origin`.
        max_horizon: Maximum horizon used to enforce TimesFM 3.0 release cutoff on retrospective split.
    """
    if split not in ("retrospective", "prospective", "all"):
        raise ValueError(f"split must be 'retrospective', 'prospective', or 'all', got {split!r}")

    panel_dates = sorted(pd.to_datetime(panel_df["week_end"]).dropna().unique())
    if len(panel_dates) < min_history_weeks:
        return pd.DataFrame(columns=["origin_date", "season", "split", "is_flusight_origin"])

    earliest_allowed = pd.Timestamp(panel_dates[min_history_weeks - 1])
    available_set = {pd.Timestamp(d) for d in panel_dates}

    flusight_origins: set[pd.Timestamp] = set()
    if flusight_ensemble_df is not None and not flusight_ensemble_df.empty:
        ref_dates = pd.to_datetime(flusight_ensemble_df["reference_date"]).dropna().unique()
        flusight_origins = {pd.Timestamp(rd) - pd.Timedelta(days=7) for rd in ref_dates}

    rows = []
    for season, cfg in SEASON_ORIGIN_WINDOWS.items():
        s_split = str(cfg["split"])
        if split != "all" and s_split != split:
            continue
        start_d = pd.Timestamp(cfg["start"])
        end_d = pd.Timestamp(cfg["end"])
        cur = start_d
        while cur <= end_d:
            if cur >= earliest_allowed and cur in available_set:
                if s_split == "retrospective":
                    max_target_date = cur + pd.Timedelta(days=7 * max_horizon)
                    if max_target_date >= TIMESFM3_RELEASE_DATE:
                        raise ValueError(
                            f"Contamination violation: retrospective origin {cur.date()} + "
                            f"h={max_horizon} ({max_target_date.date()}) >= {TIMESFM3_RELEASE_DATE.date()}"
                        )
                else:
                    if cur <= TIMESFM3_RELEASE_DATE:
                        raise ValueError(
                            f"Contamination violation: prospective origin {cur.date()} "
                            f"<= {TIMESFM3_RELEASE_DATE.date()}"
                        )
                rows.append(
                    {
                        "origin_date": cur,
                        "season": season,
                        "split": s_split,
                        "is_flusight_origin": bool(cur in flusight_origins),
                    }
                )
            cur = cur + pd.Timedelta(days=7)

    return pd.DataFrame(rows, columns=["origin_date", "season", "split", "is_flusight_origin"])


def slice_origin_window(
    panel_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    *,
    tier: str = "US",
    horizons: Iterable[int] = ALL_HORIZONS,
    max_history_weeks: int | None = None,
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH,
    holiday_lookup: dict[tuple[str, int], int] | None = None,
) -> OriginSlice:
    """Slice panel strictly at `week_end <= origin_date` and construct deterministic future covariates.

    NEVER inspects any row of `panel_df` where `week_end > origin_date`.
    """
    orig = pd.Timestamp(origin_date)
    if orig.dayofweek != 5:
        raise ValueError(f"origin_date must be a Saturday (MMWR week_end), got {orig.date()} (dayofweek={orig.dayofweek})")

    wends = pd.to_datetime(panel_df["week_end"])
    # Strict causal barrier: copy immediately so future rows are never in scope.
    hist = panel_df.loc[wends <= orig].copy()
    hist["week_end"] = pd.to_datetime(hist["week_end"])
    hist = hist.sort_values(["region", "week_end"]).reset_index(drop=True)

    if max_history_weeks is not None:
        if max_history_weeks <= 0:
            raise ValueError(f"max_history_weeks must be positive, got {max_history_weeks}")
        hist = hist.groupby("region", sort=False, group_keys=False).tail(max_history_weeks).reset_index(drop=True)

    sin_ew, cos_ew = _epiweek_cyclical(hist["epiweek"])
    hist["sin_epiweek"] = sin_ew
    hist["cos_epiweek"] = cos_ew
    if "pop" in hist.columns:
        pop_vals = pd.to_numeric(hist["pop"], errors="coerce").to_numpy(dtype=float)
        hist["log_pop"] = np.where(np.isfinite(pop_vals) & (pop_vals > 0.0), np.log(pop_vals), np.nan)

    # Build deterministic known-future covariates ONLY from origin_date, horizons,
    # regions/static pop observed <= origin_date, and configs/holidays.csv.
    lookup = holiday_lookup if holiday_lookup is not None else _load_holiday_lookup(holidays_path)
    reg_meta = hist.groupby("region", sort=True)["pop"].last() if "pop" in hist.columns else pd.Series(dtype=float)
    regions = sorted(hist["region"].unique().tolist())

    future_rows = []
    horizon_list = tuple(int(h) for h in horizons)
    for h in horizon_list:
        if h <= 0:
            raise ValueError(f"Forecast horizon must be positive, got {h}")
        f_date = orig + pd.Timedelta(days=7 * h)
        fw = Week.fromdate(f_date.date())
        f_ew = int(f"{fw.year}{fw.week:02d}")
        angle = 2.0 * np.pi * fw.week / 52.1775
        s_val = float(np.sin(angle))
        c_val = float(np.cos(angle))
        for reg in regions:
            rg = _holiday_region_group(reg, tier)
            is_hol = int(lookup.get((rg, f_ew), 0))
            pop_val = float(reg_meta[reg]) if reg in reg_meta.index and pd.notna(reg_meta[reg]) else np.nan
            log_pop = float(np.log(pop_val)) if (np.isfinite(pop_val) and pop_val > 0.0) else np.nan
            future_rows.append(
                {
                    "region": reg,
                    "horizon": h,
                    "epiweek": f_ew,
                    "week_end": pd.Timestamp(fw.enddate()),
                    "sin_epiweek": s_val,
                    "cos_epiweek": c_val,
                    "is_holiday": np.int8(is_hol),
                    "pop": pop_val,
                    "log_pop": log_pop,
                }
            )

    future_df = pd.DataFrame(
        future_rows,
        columns=["region", "horizon", "epiweek", "week_end", "sin_epiweek", "cos_epiweek", "is_holiday", "pop", "log_pop"],
    )
    future_df = future_df.sort_values(["region", "horizon"]).reset_index(drop=True)
    return OriginSlice(origin_date=orig, history_df=hist, future_known_df=future_df)


def extract_evaluation_targets(
    panel_df: pd.DataFrame,
    origin_dates: Iterable[str | pd.Timestamp],
    target_col: str,
    *,
    horizons: Iterable[int] = ALL_HORIZONS,
) -> pd.DataFrame:
    """EVALUATION-ONLY: extract realized `y_true` at `origin_date + 7 * horizon`."""
    df = panel_df[["region", "week_end", target_col]].copy()
    df["week_end"] = pd.to_datetime(df["week_end"])
    regions = sorted(df["region"].unique().tolist())

    grid_rows = []
    horizon_list = tuple(int(h) for h in horizons)
    for od in origin_dates:
        orig = pd.Timestamp(od)
        for h in horizon_list:
            t_date = orig + pd.Timedelta(days=7 * h)
            for reg in regions:
                grid_rows.append(
                    {
                        "region": reg,
                        "origin_date": orig,
                        "horizon": h,
                        "target_week_end": t_date,
                    }
                )
    grid = pd.DataFrame(grid_rows)
    out = grid.merge(
        df.rename(columns={"week_end": "target_week_end", target_col: "y_true"}),
        on=["region", "target_week_end"],
        how="left",
    )
    return out.sort_values(["origin_date", "region", "horizon"]).reset_index(drop=True)


def map_flusight_to_origin_horizon(flusight_df: pd.DataFrame) -> pd.DataFrame:
    """Map CDC FluSight (reference_date, horizon in 0..3) to benchmark (origin_date, horizon in 1..4).

    FluSight convention:
      - `reference_date` = Saturday immediately after the last observed NHSN data week.
      - `origin_date`    = `reference_date - 7 days` (last observed data Saturday).
      - `flusight_h = 0` -> `target_end_date = reference_date` -> benchmark `h = 1`.
      - `flusight_h = 3` -> `target_end_date = reference_date + 21d` -> benchmark `h = 4`.
    """
    df = flusight_df.copy()
    df["reference_date"] = pd.to_datetime(df["reference_date"])
    df["target_end_date"] = pd.to_datetime(df["target_end_date"])
    df["horizon_raw"] = pd.to_numeric(df["horizon"], errors="coerce")
    df = df.loc[df["horizon_raw"].isin([0, 1, 2, 3])].copy()
    df["origin_date"] = df["reference_date"] - pd.Timedelta(days=7)
    df["horizon"] = df["horizon_raw"].astype(int) + 1

    expected_target = df["origin_date"] + pd.to_timedelta(7 * df["horizon"], unit="D")
    bad = df.loc[df["target_end_date"] != expected_target]
    if not bad.empty:
        raise ValueError(
            f"FluSight target_end_date mismatch on {len(bad)} rows; "
            f"sample: {bad[['reference_date', 'horizon_raw', 'origin_date', 'horizon', 'target_end_date']].head(3).to_dict('records')}"
        )
    return df.drop(columns=["horizon_raw"]).reset_index(drop=True)
