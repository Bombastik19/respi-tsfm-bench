"""Mandatory Gate 2 zero-leakage corruption tests & contamination-split checks.

Corrupts ALL future rows (week_end > origin_date) to 999999 across every target and
covariate column and asserts bit-identical model inputs (history_df & future_known_df)
across retrospective and prospective origins on BOTH Tier 1 (US) and Tier 2 (WHO) panels.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.splits import (
    ALL_HORIZONS,
    TIMESFM3_RELEASE_DATE,
    extract_evaluation_targets,
    get_rolling_origins,
    map_flusight_to_origin_horizon,
    slice_origin_window,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SENTINEL = 999999


def _corrupt_future(df: pd.DataFrame, origin_date: pd.Timestamp) -> pd.DataFrame:
    corrupted = df.copy()
    future_mask = pd.to_datetime(corrupted["week_end"]) > origin_date
    assert future_mask.any(), f"Test setup error: no future rows after {origin_date.date()}"
    skip_cols = {"region", "epiweek", "week_end", "pop_quartile"}
    for col in corrupted.columns:
        if col in skip_cols:
            continue
        if pd.api.types.is_numeric_dtype(corrupted[col]):
            # Cast narrow integer flags (e.g. int8) to int64 so 999999 fits without warning
            if pd.api.types.is_integer_dtype(corrupted[col]) and corrupted[col].dtype.itemsize < 8:
                corrupted[col] = corrupted[col].astype("int64")
            corrupted.loc[future_mask, col] = SENTINEL
    return corrupted


def _assert_bit_identical_values(clean: pd.DataFrame, dirty: pd.DataFrame) -> None:
    """Assert exact bit-identical values; only ignore int8->int64 widening caused by 999999 sentinel."""
    assert list(clean.columns) == list(dirty.columns)
    assert clean.shape == dirty.shape
    pd.testing.assert_frame_equal(clean, dirty, check_exact=True, check_dtype=False)
    for col in clean.columns:
        if clean[col].dtype != dirty[col].dtype:
            assert pd.api.types.is_integer_dtype(clean[col]) and dirty[col].dtype == np.int64, (
                f"Unexpected dtype change in {col}: {clean[col].dtype} vs {dirty[col].dtype}"
            )


@pytest.mark.parametrize("origin_str", ["2023-10-07", "2024-12-14", "2026-01-17", "2026-10-03"])
@pytest.mark.parametrize("max_hist", [None, 26, 52, 104])
def test_us_panel_no_future_leakage_bit_identical(origin_str: str, max_hist: int | None) -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    origin = pd.Timestamp(origin_str)
    corrupted = _corrupt_future(us, origin)

    clean_slice = slice_origin_window(us, origin, tier="US", horizons=ALL_HORIZONS, max_history_weeks=max_hist)
    dirty_slice = slice_origin_window(corrupted, origin, tier="US", horizons=ALL_HORIZONS, max_history_weeks=max_hist)

    _assert_bit_identical_values(clean_slice.history_df, dirty_slice.history_df)
    pd.testing.assert_frame_equal(clean_slice.future_known_df, dirty_slice.future_known_df, check_exact=True)

    assert clean_slice.history_df["week_end"].max() <= origin
    assert clean_slice.future_known_df["week_end"].min() == origin + pd.Timedelta(days=7)
    if max_hist is not None:
        counts = clean_slice.history_df.groupby("region").size()
        assert (counts <= max_hist).all()

    # Zero sentinel leakage anywhere in model inputs
    for frame in (clean_slice.history_df, clean_slice.future_known_df):
        num_cols = frame.select_dtypes(include=[np.number]).columns
        assert not (frame[num_cols] == SENTINEL).any().any()


@pytest.mark.parametrize("origin_str", ["2023-10-07", "2024-12-14", "2026-01-17", "2026-10-03"])
@pytest.mark.parametrize("max_hist", [None, 26, 52, 104])
def test_who_panel_no_future_leakage_bit_identical(origin_str: str, max_hist: int | None) -> None:
    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    origin = pd.Timestamp(origin_str)
    corrupted = _corrupt_future(who, origin)

    clean_slice = slice_origin_window(who, origin, tier="WHO", horizons=ALL_HORIZONS, max_history_weeks=max_hist)
    dirty_slice = slice_origin_window(corrupted, origin, tier="WHO", horizons=ALL_HORIZONS, max_history_weeks=max_hist)

    _assert_bit_identical_values(clean_slice.history_df, dirty_slice.history_df)
    pd.testing.assert_frame_equal(clean_slice.future_known_df, dirty_slice.future_known_df, check_exact=True)

    assert clean_slice.history_df["week_end"].max() <= origin
    assert clean_slice.future_known_df["week_end"].min() == origin + pd.Timedelta(days=7)
    if max_hist is not None:
        counts = clean_slice.history_df.groupby("region").size()
        assert (counts <= max_hist).all()

    for frame in (clean_slice.history_df, clean_slice.future_known_df):
        num_cols = frame.select_dtypes(include=[np.number]).columns
        assert not (frame[num_cols] == SENTINEL).any().any()


def test_contamination_split_separation_us_and_who() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    ens = pd.read_parquet(REPO_ROOT / "data" / "processed" / "flusight_ensemble_reference.parquet")

    for name, panel, ens_ref in [("US", us, ens), ("WHO", who, None)]:
        retro = get_rolling_origins(panel, split="retrospective", flusight_ensemble_df=ens_ref)
        prosp = get_rolling_origins(panel, split="prospective", flusight_ensemble_df=ens_ref)
        assert not retro.empty, f"{name}: retrospective origins empty"
        assert not prosp.empty, f"{name}: prospective origins empty"
        assert (retro["origin_date"] + pd.Timedelta(days=56) < TIMESFM3_RELEASE_DATE).all()
        assert (prosp["origin_date"] > TIMESFM3_RELEASE_DATE).all()
        assert set(retro["origin_date"]).isdisjoint(set(prosp["origin_date"]))


def test_flusight_ensemble_mapping_alignment() -> None:
    ens = pd.read_parquet(REPO_ROOT / "data" / "processed" / "flusight_ensemble_reference.parquet")
    mapped = map_flusight_to_origin_horizon(ens)
    assert not mapped.empty
    assert set(mapped["horizon"].unique()) == {1, 2, 3, 4}
    assert (mapped["target_end_date"] == mapped["origin_date"] + pd.to_timedelta(7 * mapped["horizon"], unit="D")).all()
    assert mapped["region"].nunique() == 52


def test_extract_evaluation_targets_matches_panel() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    origin = pd.Timestamp("2024-01-06")
    targets = extract_evaluation_targets(us, [origin], "admissions", horizons=(1, 2, 3, 4))
    assert len(targets) == 52 * 4
    ca_h1 = targets.loc[(targets["region"] == "CA") & (targets["horizon"] == 1)].iloc[0]
    expected = us.loc[(us["region"] == "CA") & (us["week_end"] == origin + pd.Timedelta(days=7)), "admissions"].iloc[0]
    assert ca_h1["y_true"] == expected


def test_non_saturday_origin_rejected() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    with pytest.raises(ValueError, match="Saturday"):
        slice_origin_window(us, "2024-01-07", tier="US")  # Sunday
