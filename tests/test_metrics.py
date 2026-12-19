"""Unit tests for src/eval/metrics.py with hand-calculated analytical examples."""

import numpy as np
import pandas as pd
import pytest

from src import PREDICTION_SCHEMA_COLUMNS
from src.eval.metrics import (
    DECILE_COLS,
    average_interval_width,
    compute_seasonal_naive_scale,
    decile_wis,
    decile_wis_via_pinball,
    empirical_coverage,
    enforce_valid_quantiles,
    interval_score,
    mase,
    pinball_loss,
    score_predictions_df,
    validate_predictions_df,
)


def _make_pred_row(**overrides) -> dict:
    row = {
        "model": "test_model",
        "tier": "tier1_us",
        "covariate_set": "univariate",
        "region": "CA",
        "origin_date": pd.Timestamp("2024-01-06"),
        "horizon": 1,
        "q0.1": 8.0,
        "q0.2": 8.0,
        "q0.3": 8.0,
        "q0.4": 8.0,
        "q0.5": 10.0,
        "q0.6": 12.0,
        "q0.7": 12.0,
        "q0.8": 12.0,
        "q0.9": 12.0,
        "y_true": 10.0,
    }
    row.update(overrides)
    return row


def test_interval_score_hand_calculated() -> None:
    # Central 80% interval (alpha = 0.2), [8, 12]:
    # y = 10 (inside): IS = 4
    # y = 5 (below by 3): IS = 4 + (2/0.2)*(8 - 5) = 4 + 30 = 34
    # y = 20 (above by 8): IS = 4 + (2/0.2)*(20 - 12) = 4 + 80 = 84
    ys = np.array([10.0, 5.0, 20.0])
    lo = np.array([8.0, 8.0, 8.0])
    hi = np.array([12.0, 12.0, 12.0])
    scores = interval_score(ys, lo, hi, alpha=0.2)
    np.testing.assert_allclose(scores, [4.0, 34.0, 84.0], atol=1e-12)


def test_decile_wis_hand_calculated() -> None:
    # q0.1..q0.4 = 8, q0.5 = 10, q0.6..q0.9 = 12
    # Each of the 4 central intervals has width = 4, sum(alpha_k/2) = 0.1+0.2+0.3+0.4 = 1.0
    # Case 1: y = 10 (inside all, |y - m| = 0):
    #   total = 0 + 1.0 * 4 = 4.0 -> WIS = 4.0 / 4.5 = 8/9
    # Case 2: y = 5 (below 8 by 3, |y - m| = 5):
    #   each (alpha_k/2)*IS_k = (alpha_k/2)*4 + (l - y) = (alpha_k/2)*4 + 3
    #   total = 0.5*5 + 4.0 + 4*3 = 2.5 + 4.0 + 12.0 = 18.5 -> WIS = 18.5 / 4.5 = 37/9
    # Case 3: y = 20 (above 12 by 8, |y - m| = 10):
    #   total = 0.5*10 + 4.0 + 4*8 = 5.0 + 4.0 + 32.0 = 41.0 -> WIS = 41.0 / 4.5 = 82/9
    # Case 4: sharp exact forecast q = [10]*9, y = 10 -> WIS = 0.0
    q = np.array([
        [8, 8, 8, 8, 10, 12, 12, 12, 12],
        [8, 8, 8, 8, 10, 12, 12, 12, 12],
        [8, 8, 8, 8, 10, 12, 12, 12, 12],
        [10] * 9,
    ], dtype=float)
    y = np.array([10.0, 5.0, 20.0, 10.0])
    got = decile_wis(y, q)
    expected = np.array([8.0 / 9.0, 37.0 / 9.0, 82.0 / 9.0, 0.0])
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_decile_wis_equals_pinball_on_500_random_grids() -> None:
    rng = np.random.default_rng(42)
    raw = rng.gamma(shape=2.5, scale=10.0, size=(500, 9))
    q_mat = np.sort(raw, axis=1)
    y = rng.gamma(shape=2.5, scale=10.0, size=500)
    wis_a = decile_wis(y, q_mat)
    wis_b = decile_wis_via_pinball(y, q_mat)
    np.testing.assert_allclose(wis_a, wis_b, rtol=1e-12, atol=1e-12)


def test_pinball_loss_basic_and_nan() -> None:
    np.testing.assert_allclose(pinball_loss(12.0, 10.0, 0.9), 1.8, atol=1e-12)
    np.testing.assert_allclose(pinball_loss(8.0, 10.0, 0.9), 0.2, atol=1e-12)
    assert np.isnan(pinball_loss(np.nan, 10.0, 0.5))


def test_decile_wis_preserves_nan_y_true() -> None:
    q = np.tile(np.arange(1, 10, dtype=float), (2, 1))
    y = np.array([5.0, np.nan])
    got = decile_wis(y, q)
    assert np.isfinite(got[0])
    assert np.isnan(got[1])


def test_mase_and_seasonal_naive_scale() -> None:
    # 55 weeks where y[t] - y[t-52] = 2, 4, 6 -> scale = 4.0
    y_hist = np.zeros(55, dtype=float)
    y_hist[52] = 2.0
    y_hist[53] = 4.0
    y_hist[54] = 6.0
    scale = compute_seasonal_naive_scale(y_hist, season_length=52)
    assert scale == pytest.approx(4.0, abs=1e-12)

    # MAE = mean(|10-8|, |20-18|) = 2.0 -> MASE = 2.0 / 4.0 = 0.5
    assert mase([10.0, 20.0], [8.0, 18.0], scale) == pytest.approx(0.5, abs=1e-12)

    # NaN pairs must be ignored, not turned into zero
    y_hist_nan = y_hist.copy()
    y_hist_nan[53] = np.nan
    scale_nan = compute_seasonal_naive_scale(y_hist_nan, season_length=52)
    assert scale_nan == pytest.approx(4.0, abs=1e-12)  # mean([2, 6]) = 4.0

    assert np.isnan(mase([10.0], [8.0], scale=0.0))
    assert np.isnan(compute_seasonal_naive_scale(np.ones(10), season_length=52))


def test_coverage_and_interval_width() -> None:
    y = np.array([5.0, 10.0, 15.0, 20.0, np.nan])
    lo = np.array([6.0, 8.0, 10.0, 12.0, 0.0])
    hi = np.array([10.0, 12.0, 15.0, 18.0, 10.0])
    # Valid finite rows: 10 in [8,12] (yes), 15 in [10,15] (yes), 5 in [6,10] (no), 20 in [12,18] (no)
    assert empirical_coverage(y, lo, hi) == pytest.approx(0.5, abs=1e-12)
    assert average_interval_width(lo, hi) == pytest.approx(np.mean([4, 4, 5, 6, 10]), abs=1e-12)


def test_enforce_valid_quantiles() -> None:
    raw = np.array([[-5.0, 2.0, 1.0, 4.0, 3.0, 6.0, 8.0, 7.0, 9.0]])
    fixed = enforce_valid_quantiles(raw)
    expected = np.array([[0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 8.0, 8.0, 9.0]])
    np.testing.assert_allclose(fixed, expected, atol=1e-12)


def test_validate_predictions_df_guards() -> None:
    good = pd.DataFrame([_make_pred_row()])
    assert list(good.columns) == PREDICTION_SCHEMA_COLUMNS
    validate_predictions_df(good)

    # Missing column
    with pytest.raises(ValueError, match="missing required schema columns"):
        validate_predictions_df(good.drop(columns=["q0.5"]))

    # Negative quantile
    with pytest.raises(ValueError, match="non-negativity"):
        validate_predictions_df(pd.DataFrame([_make_pred_row(**{"q0.1": -0.5})]))

    # Crossing quantile
    with pytest.raises(ValueError, match="monotonicity"):
        validate_predictions_df(pd.DataFrame([_make_pred_row(**{"q0.3": 15.0})]))

    # NaN quantile
    with pytest.raises(ValueError, match="NaN"):
        validate_predictions_df(pd.DataFrame([_make_pred_row(**{"q0.9": np.nan})]))

    # Mixed Tier 1 and Tier 2 pooling
    mixed = pd.DataFrame([_make_pred_row(tier="tier1_us"), _make_pred_row(tier="tier2_who", region="ARM")])
    with pytest.raises(ValueError, match="Never pool Tier 1"):
        validate_predictions_df(mixed)


def test_score_predictions_df_full() -> None:
    df = pd.DataFrame([
        _make_pred_row(y_true=10.0),
        _make_pred_row(horizon=2, y_true=5.0),
        _make_pred_row(horizon=3, y_true=20.0),
    ])
    df["q0.025"] = 4.0
    df["q0.975"] = 21.0
    scored = score_predictions_df(df, scales={"CA": 2.0})
    assert scored.loc[0, "n"] == 3
    assert scored.loc[0, "wis"] == pytest.approx(np.mean([8 / 9, 37 / 9, 82 / 9]), abs=1e-12)
    assert scored.loc[0, "mae"] == pytest.approx(np.mean([0, 5, 10]), abs=1e-12)
    assert scored.loc[0, "mase"] == pytest.approx(2.5, abs=1e-12)
    assert scored.loc[0, "cov_80"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert scored.loc[0, "cov_95"] == pytest.approx(1.0, abs=1e-12)
    assert "cov_50_interp" in scored.columns

    # Refuse mixed tiers unless tier is in group_cols
    mixed = pd.concat([df, df.assign(tier="tier2_who", region="ARM")], ignore_index=True)
    with pytest.raises(ValueError, match="Never pool Tier 1"):
        score_predictions_df(mixed)
    grouped = score_predictions_df(mixed, group_cols=["tier"])
    assert set(grouped["tier"]) == {"tier1_us", "tier2_who"}
