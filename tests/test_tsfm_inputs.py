"""CPU unit & 999999 future-corruption leakage tests for Phase 4 TSFM input builders.

Does NOT download GPU weights or require torch/timesfm/chronos on laptop CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import DECILE_COLS, validate_predictions_df
from src.eval.splits import ALL_HORIZONS, slice_origin_window
from src.models.common import checkpoint_path, finalize_predictions_df
from src.models.run_tsfm import ALL_TSFM_KEYS, build_tsfm_jobs
from src.models.tsfm_inputs import (
    TSFM_ED_PAST_COLS,
    TSFM_ENV_PAST_COLS,
    TSFM_KNOWN_FUTURE_COLS,
    build_chronos2_inputs,
    build_timesfm25_inputs,
    build_timesfm3_inputs,
    postprocess_tsfm_quantiles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = 999999


def _corrupt_future(df: pd.DataFrame, origin_date: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    mask = pd.to_datetime(out["week_end"]) > origin_date
    assert mask.any()
    for col in out.columns:
        if col in {"region", "epiweek", "week_end", "pop_quartile"}:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            if pd.api.types.is_integer_dtype(out[col]) and out[col].dtype.itemsize < 8:
                out[col] = out[col].astype("int64")
            out.loc[mask, col] = SENTINEL
    return out


def test_tsfm_job_matrix_counts() -> None:
    jobs = build_tsfm_jobs("all", set(ALL_TSFM_KEYS))
    assert len(jobs) == 22  # 4 (timesfm25) + 9 (timesfm3) + 9 (chronos2)
    assert sum(j["key"] == "timesfm25" for j in jobs) == 4
    assert sum(j["key"] == "timesfm3" for j in jobs) == 9
    assert sum(j["key"] == "chronos2" for j in jobs) == 9

    names = [
        checkpoint_path(
            Path("results/predictions"),
            tier=j["tier"],
            target_col=j["target_col"],
            model=j["model"],
            covariate_set=j["covariate_set"],
        ).name
        for j in jobs
    ]
    assert len(names) == len(set(names))


def test_timesfm3_channels_first_shapes_and_who_skip_pol() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    slc_us = slice_origin_window(us, "2024-12-14", tier="US", horizons=ALL_HORIZONS)

    regs_u, ctx_u, po_u, pf_u = build_timesfm3_inputs(slc_us, target_col="admissions", covariate_set="univariate")
    assert len(regs_u) == 52
    assert po_u is None and pf_u is None
    assert ctx_u[0].ndim == 1 and ctx_u[0].dtype == np.float32

    regs_e, ctx_e, po_e, pf_e = build_timesfm3_inputs(slc_us, target_col="admissions", covariate_set="env_holiday_ed")
    assert len(regs_e) == 52
    assert po_e is not None and pf_e is not None
    expected_c_past = len(TSFM_ENV_PAST_COLS) + len(TSFM_ED_PAST_COLS)
    assert po_e[0].shape == (expected_c_past, len(ctx_e[0]))
    assert pf_e[0].shape == (len(TSFM_KNOWN_FUTURE_COLS), len(ctx_e[0]) + len(ALL_HORIZONS))

    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    slc_who = slice_origin_window(who, "2024-12-14", tier="WHO", horizons=ALL_HORIZONS)
    regs_sari, ctx_sari, po_sari, pf_sari = build_timesfm3_inputs(slc_who, target_col="sari", covariate_set="env_holiday")
    assert "ARM" in regs_sari
    assert "POL" not in regs_sari  # POL has 0 SARI rows -> cleanly skipped
    assert po_sari is not None and po_sari[0].shape == (len(TSFM_ENV_PAST_COLS), len(ctx_sari[0]))
    assert pf_sari is not None and pf_sari[0].shape == (len(TSFM_KNOWN_FUTURE_COLS), len(ctx_sari[0]) + 8)


def test_chronos2_future_df_strictly_known_future_only() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    slc_us = slice_origin_window(us, "2024-12-14", tier="US", horizons=ALL_HORIZONS)

    regs, ctx_u, fut_u = build_chronos2_inputs(slc_us, target_col="admissions", covariate_set="univariate")
    assert len(regs) == 52 and fut_u is None
    assert list(ctx_u.columns) == ["region", "week_end", "target"]

    _, ctx_ed, fut_ed = build_chronos2_inputs(slc_us, target_col="admissions", covariate_set="env_holiday_ed")
    assert fut_ed is not None
    assert list(fut_ed.columns) == ["region", "week_end", *TSFM_KNOWN_FUTURE_COLS]
    assert "target" not in fut_ed.columns
    assert "ed_pct" not in fut_ed.columns
    assert "pm25_mean" not in fut_ed.columns
    assert ctx_ed["week_end"].max() <= pd.Timestamp("2024-12-14")
    assert fut_ed["week_end"].min() == pd.Timestamp("2024-12-21")
    assert len(fut_ed) == 52 * 8


@pytest.mark.parametrize("origin_str", ["2023-10-07", "2024-12-14", "2026-01-17", "2026-10-03"])
def test_us_tsfm_inputs_zero_future_leakage(origin_str: str) -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    origin = pd.Timestamp(origin_str)
    dirty = _corrupt_future(us, origin)

    s_clean = slice_origin_window(us, origin, tier="US", horizons=ALL_HORIZONS)
    s_dirty = slice_origin_window(dirty, origin, tier="US", horizons=ALL_HORIZONS)

    # TimesFM 2.5
    r1, c1 = build_timesfm25_inputs(s_clean, target_col="admissions")
    r2, c2 = build_timesfm25_inputs(s_dirty, target_col="admissions")
    assert r1 == r2
    for a, b in zip(c1, c2):
        np.testing.assert_array_equal(a, b)
        assert not (a == SENTINEL).any()

    # TimesFM 3.0 (env_holiday_ed)
    r1, c1, po1, pf1 = build_timesfm3_inputs(s_clean, target_col="admissions", covariate_set="env_holiday_ed")
    r2, c2, po2, pf2 = build_timesfm3_inputs(s_dirty, target_col="admissions", covariate_set="env_holiday_ed")
    assert r1 == r2
    assert po1 is not None and po2 is not None and pf1 is not None and pf2 is not None
    for a, b in zip(c1, c2):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(po1, po2):
        np.testing.assert_array_equal(a, b)
        assert not (a == SENTINEL).any()
    for a, b in zip(pf1, pf2):
        np.testing.assert_array_equal(a, b)
        assert not (a == SENTINEL).any()

    # Chronos-2 (env_holiday_ed)
    r1, ctx1, f1 = build_chronos2_inputs(s_clean, target_col="admissions", covariate_set="env_holiday_ed")
    r2, ctx2, f2 = build_chronos2_inputs(s_dirty, target_col="admissions", covariate_set="env_holiday_ed")
    assert r1 == r2
    pd.testing.assert_frame_equal(ctx1, ctx2, check_exact=True)
    assert f1 is not None and f2 is not None
    pd.testing.assert_frame_equal(f1, f2, check_exact=True)


@pytest.mark.parametrize("origin_str", ["2023-10-07", "2024-12-14", "2026-01-17", "2026-10-03"])
def test_who_tsfm_inputs_zero_future_leakage(origin_str: str) -> None:
    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    origin = pd.Timestamp(origin_str)
    dirty = _corrupt_future(who, origin)

    s_clean = slice_origin_window(who, origin, tier="WHO", horizons=ALL_HORIZONS)
    s_dirty = slice_origin_window(dirty, origin, tier="WHO", horizons=ALL_HORIZONS)

    r1, c1, po1, pf1 = build_timesfm3_inputs(s_clean, target_col="sari", covariate_set="env_holiday")
    r2, c2, po2, pf2 = build_timesfm3_inputs(s_dirty, target_col="sari", covariate_set="env_holiday")
    assert r1 == r2
    for a, b in zip(c1, c2):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(po1, po2):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(pf1, pf2):
        np.testing.assert_array_equal(a, b)

    r1, ctx1, f1 = build_chronos2_inputs(s_clean, target_col="positivity_rate", covariate_set="env_holiday")
    r2, ctx2, f2 = build_chronos2_inputs(s_dirty, target_col="positivity_rate", covariate_set="env_holiday")
    assert r1 == r2
    pd.testing.assert_frame_equal(ctx1, ctx2, check_exact=True)
    pd.testing.assert_frame_equal(f1, f2, check_exact=True)


def test_postprocess_and_finalize_mocked_tsfm_outputs() -> None:
    raw = np.array([[-2.0, 1.5, 0.8, 0.4, 0.6, 0.9, 1.2, 1.0, 1.4]])
    fixed_count = postprocess_tsfm_quantiles(raw, is_rate_target=False)
    np.testing.assert_allclose(fixed_count, [[0.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]])

    fixed_rate = postprocess_tsfm_quantiles(raw, is_rate_target=True)
    assert (fixed_rate >= 0.0).all() and (fixed_rate <= 1.0).all()

    df = pd.DataFrame([{"region": "ARM", "origin_date": pd.Timestamp("2024-12-14"), "horizon": 1, "y_true": 0.25, **{c: raw[0, j] for j, c in enumerate(DECILE_COLS)}}])
    out = finalize_predictions_df(df, model="timesfm_3p0", tier="tier2_who_positivity", covariate_set="env_holiday", is_rate_target=True)
    validate_predictions_df(out)
    assert (out[DECILE_COLS].to_numpy() >= 0.0).all()
    assert (out[DECILE_COLS].to_numpy() <= 1.0).all()


def test_kaggle_phase4_notebook_valid_nbformat4() -> None:
    nb_path = REPO_ROOT / "notebooks" / "kaggle_phase4_tsfm.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    assert all("".join(c["source"]).strip() for c in code_cells)
