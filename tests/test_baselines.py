"""Unit & zero-leakage corruption tests for all Phase 3 CPU baselines."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import DECILE_COLS, validate_predictions_df
from src.eval.splits import PRIMARY_HORIZONS
from src.models.classical import run_autoets, run_harmonic_arimax
from src.models.common import is_checkpoint_valid, save_checkpoint_atomic
from src.models.flusight_ensemble import run_flusight_ensemble
from src.models.lgbm_quantile import run_lgbm_quantile
from src.models.naive_baselines import run_flat_persistence, run_seasonal_naive

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIGIN = pd.Timestamp("2024-12-14")
SENTINEL = 999999


def _us_mini() -> pd.DataFrame:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    return us.loc[us["region"].isin(["CA", "NY", "WY"])].copy().reset_index(drop=True)


def _who_mini() -> pd.DataFrame:
    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    return who.loc[who["region"].isin(["ARM", "GEO"])].copy().reset_index(drop=True)


def _origins_df() -> pd.DataFrame:
    return pd.DataFrame(
        [{"origin_date": ORIGIN, "season": "2024-2025", "split": "retrospective", "is_flusight_origin": True}]
    )


def _corrupt_future(df: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    mask = pd.to_datetime(out["week_end"]) > origin
    assert mask.any()
    for col in out.columns:
        if col in {"region", "epiweek", "week_end", "pop_quartile"}:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            if pd.api.types.is_integer_dtype(out[col]) and out[col].dtype.itemsize < 8:
                out[col] = out[col].astype("int64")
            out.loc[mask, col] = SENTINEL
    return out


def _assert_same_quantiles(clean_df: pd.DataFrame, dirty_df: pd.DataFrame) -> None:
    keys = ["region", "origin_date", "horizon"]
    pd.testing.assert_frame_equal(clean_df[keys], dirty_df[keys], check_exact=True)
    pd.testing.assert_frame_equal(clean_df[DECILE_COLS], dirty_df[DECILE_COLS], check_exact=True)


def test_naive_baselines_schema_and_no_leakage() -> None:
    us = _us_mini()
    dirty = _corrupt_future(us, ORIGIN)
    odf = _origins_df()

    for fn in (run_seasonal_naive, run_flat_persistence):
        c = fn(us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", horizons=(1, 2, 3, 4, 5, 6, 7, 8))
        d = fn(dirty, odf, tier="tier1_us", target_col="admissions", tier_arg="US", horizons=(1, 2, 3, 4, 5, 6, 7, 8))
        validate_predictions_df(c)
        assert len(c) == 3 * 8
        _assert_same_quantiles(c, d)


def test_autoets_schema_and_no_leakage() -> None:
    us = _us_mini()
    dirty = _corrupt_future(us, ORIGIN)
    odf = _origins_df()

    c = run_autoets(us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", horizons=PRIMARY_HORIZONS, n_jobs=1)
    d = run_autoets(dirty, odf, tier="tier1_us", target_col="admissions", tier_arg="US", horizons=PRIMARY_HORIZONS, n_jobs=1)
    validate_predictions_df(c)
    assert len(c) == 3 * 4
    _assert_same_quantiles(c, d)


@pytest.mark.parametrize("cov_set", ["univariate", "env_holiday", "env_holiday_ed"])
def test_harmonic_arimax_all_tiers_and_no_leakage(cov_set: str) -> None:
    us = _us_mini()
    odf = _origins_df()
    c = run_harmonic_arimax(
        us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", covariate_set=cov_set, horizons=PRIMARY_HORIZONS, n_jobs=1
    )
    validate_predictions_df(c)
    assert len(c) == 3 * 4
    if cov_set == "env_holiday_ed":
        d = run_harmonic_arimax(
            _corrupt_future(us, ORIGIN),
            odf,
            tier="tier1_us",
            target_col="admissions",
            tier_arg="US",
            covariate_set=cov_set,
            horizons=PRIMARY_HORIZONS,
            n_jobs=1,
        )
        _assert_same_quantiles(c, d)


@pytest.mark.parametrize("cov_set", ["univariate", "env_holiday", "env_holiday_ed"])
def test_lgbm_quantile_all_tiers_and_no_leakage(cov_set: str) -> None:
    us = _us_mini()
    odf = _origins_df()
    c = run_lgbm_quantile(
        us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", covariate_set=cov_set, horizons=PRIMARY_HORIZONS, n_jobs=1
    )
    validate_predictions_df(c)
    assert len(c) == 3 * 4
    if cov_set == "env_holiday_ed":
        d = run_lgbm_quantile(
            _corrupt_future(us, ORIGIN),
            odf,
            tier="tier1_us",
            target_col="admissions",
            tier_arg="US",
            covariate_set=cov_set,
            horizons=PRIMARY_HORIZONS,
            n_jobs=1,
        )
        _assert_same_quantiles(c, d)


def test_lgbm_scarcity_and_who_positivity_bounds() -> None:
    us = _us_mini()
    odf = _origins_df()
    c26 = run_lgbm_quantile(
        us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", covariate_set="univariate", horizons=PRIMARY_HORIZONS, max_history_weeks=26, n_jobs=1
    )
    validate_predictions_df(c26)
    assert len(c26) == 3 * 4

    c52 = run_lgbm_quantile(
        us, odf, tier="tier1_us", target_col="admissions", tier_arg="US", covariate_set="env_holiday_ed", horizons=PRIMARY_HORIZONS, max_history_weeks=52, n_jobs=1
    )
    d52 = run_lgbm_quantile(
        _corrupt_future(us, ORIGIN),
        odf,
        tier="tier1_us",
        target_col="admissions",
        tier_arg="US",
        covariate_set="env_holiday_ed",
        horizons=PRIMARY_HORIZONS,
        max_history_weeks=52,
        n_jobs=1,
    )
    _assert_same_quantiles(c52, d52)

    who = _who_mini()
    pos = run_lgbm_quantile(
        who, odf, tier="tier2_who_positivity", target_col="positivity_rate", tier_arg="WHO", covariate_set="env_holiday", horizons=PRIMARY_HORIZONS, is_rate_target=True, n_jobs=1
    )
    validate_predictions_df(pos)
    q_mat = pos[DECILE_COLS].to_numpy(dtype=float)
    assert (q_mat >= 0.0).all() and (q_mat <= 1.0).all()


def test_flusight_ensemble_adapter_schema() -> None:
    us = _us_mini()
    ens = pd.read_parquet(REPO_ROOT / "data" / "processed" / "flusight_ensemble_reference.parquet")
    ens_sub = ens.loc[ens["region"].isin(["CA", "NY", "WY"])].copy()
    out = run_flusight_ensemble(us, ens_sub, _origins_df())
    validate_predictions_df(out)
    assert len(out) == 3 * 4
    assert set(out["horizon"].unique()) == {1, 2, 3, 4}


def test_atomic_checkpoint_roundtrip(tmp_path: Path) -> None:
    us = _us_mini()
    df = run_seasonal_naive(us, _origins_df(), tier="tier1_us", target_col="admissions", tier_arg="US", horizons=PRIMARY_HORIZONS)
    ckpt = tmp_path / "test_ckpt.parquet"
    assert not is_checkpoint_valid(ckpt, expected_origins=1)
    save_checkpoint_atomic(df, ckpt)
    assert is_checkpoint_valid(ckpt, expected_origins=1)
    assert not is_checkpoint_valid(ckpt, expected_origins=2)
