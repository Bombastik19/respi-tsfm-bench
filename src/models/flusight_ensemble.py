"""Official CDC FluSight-ensemble reference scorer adapter (Tier 1 US, h=1..4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import DECILE_COLS, DECILE_LEVELS
from src.eval.splits import extract_evaluation_targets, map_flusight_to_origin_horizon
from src.models.common import finalize_predictions_df


def run_flusight_ensemble(
    us_panel_df: pd.DataFrame,
    flusight_ref_df: pd.DataFrame,
    origins_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align official CDC FluSight-ensemble forecasts to exact benchmark origins & decile grid."""
    mapped = map_flusight_to_origin_horizon(flusight_ref_df)
    target_origins = set(pd.to_datetime(origins_df["origin_date"]).tolist())
    mapped = mapped.loc[mapped["origin_date"].isin(target_origins)].copy()

    # Keep exact deciles 0.1..0.9 with float tolerance
    q_vals = mapped["quantile"].to_numpy(dtype=float)
    keep_mask = np.zeros(len(mapped), dtype=bool)
    q_labels = np.full(len(mapped), "", dtype=object)
    for tau, col in zip(DECILE_LEVELS, DECILE_COLS):
        m = np.isclose(q_vals, tau, atol=1e-6)
        keep_mask |= m
        q_labels[m] = col

    mapped["q_col"] = q_labels
    mapped = mapped.loc[keep_mask].copy()
    if mapped.empty:
        raise ValueError("No FluSight-ensemble forecasts overlap the requested origins_df!")

    piv = mapped.pivot_table(
        index=["region", "origin_date", "horizon"],
        columns="q_col",
        values="value",
        aggfunc="first",
    ).reset_index()

    missing_q = [c for c in DECILE_COLS if c not in piv.columns]
    if missing_q:
        raise ValueError(f"FluSight-ensemble missing decile columns: {missing_q}")

    piv = piv.dropna(subset=DECILE_COLS).copy()
    targets = extract_evaluation_targets(
        us_panel_df,
        sorted(piv["origin_date"].unique()),
        "admissions",
        horizons=(1, 2, 3, 4),
    )
    merged = piv.merge(
        targets[["region", "origin_date", "horizon", "y_true"]],
        on=["region", "origin_date", "horizon"],
        how="left",
    )
    return finalize_predictions_df(
        merged,
        model="flusight_ensemble",
        tier="tier1_us",
        covariate_set="reference",
        is_rate_target=False,
    )
