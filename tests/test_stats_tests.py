"""Unit tests for Phase 6 statistical significance tests, BH-FDR, and output table separation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.stats_tests import (
    benjamini_hochberg_fdr,
    block_bootstrap_ci,
    diebold_mariano_test,
    wilcoxon_signed_rank,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_benjamini_hochberg_fdr_hand_calculated() -> None:
    # Hand-calculated example: p = [0.01, 0.04, 0.03, 0.20], m = 4
    # Sorted: (0.01, r=1) -> 0.04; (0.03, r=2) -> 0.06; (0.04, r=3) -> 0.05333...; (0.20, r=4) -> 0.20
    # Backward cummin: [0.04, 0.05333333, 0.05333333, 0.20]
    # Back to original order: [0.04, 0.05333333, 0.05333333, 0.20]
    p = np.array([0.01, 0.04, 0.03, 0.20])
    got = benjamini_hochberg_fdr(p)
    expected = np.array([0.04, 0.16 / 3.0, 0.16 / 3.0, 0.20])
    np.testing.assert_allclose(got, expected, atol=1e-12)

    # NaN preservation & bounds
    p_nan = np.array([0.01, np.nan, 0.50])
    q_nan = benjamini_hochberg_fdr(p_nan)
    assert np.isnan(q_nan[1])
    np.testing.assert_allclose(q_nan[[0, 2]], [0.02, 0.50], atol=1e-12)
    assert np.all((q_nan[[0, 2]] >= 0.0) & (q_nan[[0, 2]] <= 1.0))


def test_diebold_mariano_and_wilcoxon() -> None:
    rng = np.random.default_rng(123)
    # Identical zero differences -> neutral stat & p = 1.0
    zeros = np.zeros(20)
    assert diebold_mariano_test(zeros, horizon_lag=4) == (0.0, 1.0)
    assert wilcoxon_signed_rank(zeros) == (0.0, 1.0)

    # Strong negative shift (Model A clearly better than Model B)
    d_sig = -5.0 + rng.normal(0.0, 1.0, size=40)
    dm_stat, dm_p = diebold_mariano_test(d_sig, horizon_lag=4)
    w_stat, w_p = wilcoxon_signed_rank(d_sig)
    assert dm_stat < -5.0 and dm_p < 1e-4
    assert w_p < 1e-4

    # Short series edge cases
    assert np.isnan(diebold_mariano_test([1.0, 2.0])[0])
    assert np.isnan(wilcoxon_signed_rank([1.0, 2.0, 3.0])[1])


def test_block_bootstrap_ci_deterministic_and_brackets_mean() -> None:
    rng = np.random.default_rng(9)
    d = -2.0 + rng.normal(0.0, 1.0, size=50)
    ci1 = block_bootstrap_ci(d, block_len=4, n_boot=1000, seed=42)
    ci2 = block_bootstrap_ci(d, block_len=4, n_boot=1000, seed=42)
    assert ci1 == ci2
    assert ci1[0] < float(np.mean(d)) < ci1[1]
    assert ci1[1] < 0.0


def test_phase6_tables_strictly_separated() -> None:
    t_dir = REPO_ROOT / "results" / "tables"
    if not (t_dir / "stats_tier1_us_overall.csv").exists():
        pytest.skip("Run src/analysis/stats_tests.py first")
    us = pd.read_csv(t_dir / "stats_tier1_us_overall.csv")
    who = pd.read_csv(t_dir / "stats_tier2_who_overall.csv")
    arm = pd.read_csv(t_dir / "stats_tier2_armenia_only.csv")
    assert set(us["tier"]) == {"tier1_us"}
    assert set(who["tier"]).issubset({"tier2_who_sari", "tier2_who_ili", "tier2_who_positivity"})
    assert set(arm["scope"]) == {"ARM_only"}
    assert (us["dm_q_fdr"].dropna().between(0.0, 1.0)).all()
