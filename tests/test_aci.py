"""Unit & strict zero-leakage tests for Phase 5 ACI calibration and backfill snapshot isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.backfill_test import build_as_of_panel_for_origin
from src.eval.metrics import DECILE_COLS, empirical_coverage
from src.models.aci import run_aci_calibration

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = 999999.0


def _make_synthetic_preds(n_origins: int = 40, under_cover: bool = True, region: str = "CA", pop_q: str = "Q4") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = pd.Timestamp("2024-01-06")
    rows = []
    for k in range(n_origins):
        orig = start + pd.Timedelta(days=7 * k)
        for h in (1, 4):
            y = float(max(0.0, 100.0 + rng.normal(0.0, 40.0)))
            half = 12.0 if under_cover else 55.0
            qs = np.linspace(max(0.0, 100.0 - half), 100.0 + half, 9)
            rows.append({
                "model": "syn",
                "tier": "tier1_us",
                "covariate_set": "univariate",
                "region": region,
                "origin_date": orig,
                "horizon": h,
                **{c: float(qs[j]) for j, c in enumerate(DECILE_COLS)},
                "y_true": y,
                "pop_quartile": pop_q,
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("group_by", ["region", "pop_quartile"])
def test_aci_strict_horizon_zero_future_leakage(group_by: str) -> None:
    df_a = _make_synthetic_preds(n_origins=25, region="CA", pop_q="Q4")
    df_b = _make_synthetic_preds(n_origins=25, region="TX", pop_q="Q4")
    clean = pd.concat([df_a, df_b], ignore_index=True)

    t_origin = pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * 15)
    dirty = clean.copy()
    # Corrupt EVERY row whose target_week_end = origin_date + 7*h > t_origin
    # (includes earlier origins s < t_origin for h=4 whose outcome hasn't occurred yet!)
    target_end = dirty["origin_date"] + pd.to_timedelta(7 * dirty["horizon"], unit="D")
    leak_mask = target_end > t_origin
    assert leak_mask.any()
    dirty.loc[leak_mask, "y_true"] = SENTINEL

    out_c = run_aci_calibration(clean, group_by=group_by)
    out_d = run_aci_calibration(dirty, group_by=group_by)

    check_cols = ["lower_80_aci", "upper_80_aci", "lower_95_aci", "upper_95_aci", "alpha_t_80", "alpha_t_95"]
    sc = out_c.loc[out_c["origin_date"] == t_origin, ["region", "horizon", *check_cols]].reset_index(drop=True)
    sd = out_d.loc[out_d["origin_date"] == t_origin, ["region", "horizon", *check_cols]].reset_index(drop=True)
    pd.testing.assert_frame_equal(sc, sd, check_exact=True)


def test_aci_monotonic_nesting_and_rate_bounds() -> None:
    df = _make_synthetic_preds(n_origins=30)
    cal = run_aci_calibration(df, is_rate_target=False)
    assert (cal["lower_95_aci"] >= 0.0).all()
    assert (cal["lower_95_aci"] <= cal["lower_80_aci"] + 1e-12).all()
    assert (cal["lower_80_aci"] <= cal["q0.5"] + 1e-12).all()
    assert (cal["q0.5"] <= cal["upper_80_aci"] + 1e-12).all()
    assert (cal["upper_80_aci"] <= cal["upper_95_aci"] + 1e-12).all()

    rate_df = df.copy()
    for c in DECILE_COLS:
        rate_df[c] = np.clip(rate_df[c] / 200.0, 0.0, 1.0)
    rate_df["y_true"] = np.clip(rate_df["y_true"] / 200.0, 0.0, 1.0)
    rate_cal = run_aci_calibration(rate_df, is_rate_target=True)
    for col in ("lower_95_aci", "lower_80_aci", "upper_80_aci", "upper_95_aci"):
        assert (rate_cal[col] >= 0.0).all() and (rate_cal[col] <= 1.0).all()


def test_aci_repairs_severe_undercoverage() -> None:
    df = _make_synthetic_preds(n_origins=60, under_cover=True)
    h1 = df.loc[df["horizon"] == 1].copy()
    cal = run_aci_calibration(h1, gamma=0.08, window=40, min_calib=5)
    # Score strictly after warm-up (last 45 origins)
    eval_slc = cal.iloc[15:]
    raw_c80 = empirical_coverage(eval_slc["y_true"], eval_slc["lower_80_raw"], eval_slc["upper_80_raw"])
    aci_c80 = empirical_coverage(eval_slc["y_true"], eval_slc["lower_80_aci"], eval_slc["upper_80_aci"])
    assert raw_c80 < 0.50
    assert aci_c80 > raw_c80 + 0.25
    assert 0.65 <= aci_c80 <= 0.95


def test_backfill_snapshot_causal_barrier_and_notebook() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    orig = pd.Timestamp("2025-12-13")
    snap = pd.DataFrame([
        {"origin_date": orig, "as_of": orig + pd.Timedelta(days=4), "region": "CA", "week_end": orig, "target": "wk inc flu hosp", "observation": 123.0},
        {"origin_date": orig, "as_of": orig + pd.Timedelta(days=4), "region": "CA", "week_end": orig + pd.Timedelta(days=7), "target": "wk inc flu hosp", "observation": SENTINEL},
    ])
    rt_panel = build_as_of_panel_for_origin(us, snap, orig)
    assert rt_panel["week_end"].max() <= orig
    assert float(rt_panel.loc[(rt_panel["region"] == "CA") & (rt_panel["week_end"] == orig), "admissions"].iloc[0]) == 123.0
    assert not (rt_panel["admissions"] == SENTINEL).any()

    nb = json.loads((REPO_ROOT / "notebooks" / "kaggle_phase5_backfill_tsfm.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4


def test_aci_pop_quartile_effective_gamma_rescaled() -> None:
    parts = [_make_synthetic_preds(n_origins=20, under_cover=True, region=f"S{i}", pop_q="Q4") for i in range(10)]
    df = pd.concat(parts, ignore_index=True)
    h1 = df.loc[df["horizon"] == 1].copy()
    cal = run_aci_calibration(h1, gamma=0.05, window=40, min_calib=5, group_by="pop_quartile")
    # Max step in alpha_t_80 between consecutive origins with 10 regions must be <= ~gamma (0.05),
    # NOT 10 * gamma (0.50).
    alpha_seq = cal.groupby("origin_date")["alpha_t_80"].first().to_numpy()
    max_step = float(np.max(np.abs(np.diff(alpha_seq))))
    assert max_step <= 0.05 + 1e-9
