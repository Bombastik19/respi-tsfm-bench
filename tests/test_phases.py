"""Unit tests for src/eval/phases.py (evaluation-only phase labeling & FluSight bins)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from epiweeks import Week

from src.eval.phases import (
    ALL_PHASES,
    PHASE_BASELINE,
    PHASE_DECLINE,
    PHASE_MISSING,
    PHASE_ONSET,
    PHASE_PEAK,
    assign_population_quartiles,
    assign_respiratory_season,
    label_epidemic_phases,
    label_flusight_rate_change,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_assign_respiratory_season() -> None:
    s = assign_respiratory_season([202339, 202340, 202401, 202439, 202440])
    assert list(s) == ["2022-2023", "2023-2024", "2023-2024", "2023-2024", "2024-2025"]


def test_label_epidemic_phases_synthetic_wave() -> None:
    # Build 2023-W40..2024-W39 (52 weeks) with a clean symmetric epidemic peak at week index 15
    w = Week(2023, 40)
    rows = []
    for k in range(52):
        if k < 8:
            val = 10.0  # baseline
        elif k < 15:
            # Steep exponential growth (>= 25% over 2 weeks)
            val = float(round(20.0 * (1.4 ** (k - 8)), 2))
        elif k == 15:
            val = 250.0  # exact peak
        elif k < 24:
            # Decline staying above threshold
            val = float(round(220.0 - 20.0 * (k - 16), 2))
        elif k == 30:
            val = np.nan  # missing observation preserved
        else:
            val = 10.0  # off-season baseline
        rows.append(
            {
                "region": "SYN",
                "epiweek": int(f"{w.year}{w.week:02d}"),
                "week_end": pd.Timestamp(w.enddate()),
                "admissions": val,
            }
        )
        w = w + 1
    df = pd.DataFrame(rows)
    out = label_epidemic_phases(df, "admissions")

    # Peak window is strictly positions 13..17 (peak_pos=15 ± 2)
    peak_rows = out.loc[out["epi_phase"] == PHASE_PEAK]
    assert len(peak_rows) == 5
    assert set(peak_rows.index) == {13, 14, 15, 16, 17}

    # Onset acceleration occurs strictly before peak_pos - 2 with >= 25% 2-week growth
    onset_rows = out.loc[out["epi_phase"] == PHASE_ONSET]
    assert len(onset_rows) >= 3
    assert onset_rows.index.max() < 13

    # Post-peak decline occurs strictly after peak_pos + 2
    dec_rows = out.loc[out["epi_phase"] == PHASE_DECLINE]
    assert len(dec_rows) >= 3
    assert dec_rows.index.min() > 17

    # Missing row must stay "missing"
    assert out.loc[30, "epi_phase"] == PHASE_MISSING
    # Off-season low weeks are baseline
    assert out.loc[40, "epi_phase"] == PHASE_BASELINE


def test_label_flusight_rate_change_including_count_guardrail() -> None:
    pop = np.array([1_000_000.0, 1_000_000.0, 1_000_000.0, 100_000.0, 1_000_000.0, 1_000_000.0])
    # For h=1: stable_abs=0.3, large_abs=1.7 per 100k (1M pop => 3 and 17 admissions)
    # Row 0: +1 adm -> |count|<10 => stable
    # Row 1: +12 adm (1.2/100k) => increase
    # Row 2: +25 adm (2.5/100k) => large_increase
    # Row 3: 100k pop, +5 adm (5.0/100k) -> |count|<10 guardrail => stable!
    # Row 4: -12 adm (-1.2/100k) => decrease
    # Row 5: -25 adm (-2.5/100k) => large_decrease
    y0 = np.array([10.0, 10.0, 10.0, 5.0, 40.0, 40.0])
    yt = np.array([11.0, 22.0, 35.0, 10.0, 28.0, 15.0])
    h = np.array([1, 1, 1, 1, 1, 1])
    labels = label_flusight_rate_change(y0, yt, pop, h)
    assert list(labels) == ["stable", "increase", "large_increase", "stable", "decrease", "large_decrease"]


def test_assign_population_quartiles() -> None:
    meta = pd.DataFrame({
        "region": ["A", "B", "C", "D", "E", "F", "G", "H", "US"],
        "pop": [1, 2, 3, 4, 5, 6, 7, 8, 36],
    })
    out = assign_population_quartiles(meta)
    assert out.loc[out["region"] == "US", "pop_quartile"].iloc[0] == "NAT"
    assert set(out.loc[out["region"] != "US", "pop_quartile"]) == {"Q1", "Q2", "Q3", "Q4"}
    assert out.loc[out["region"] == "A", "pop_quartile"].iloc[0] == "Q1"
    assert out.loc[out["region"] == "H", "pop_quartile"].iloc[0] == "Q4"


def test_phases_smoke_on_real_panels() -> None:
    us = pd.read_parquet(REPO_ROOT / "data" / "processed" / "us_weekly_panel.parquet")
    us_sub = us.loc[us["region"].isin(["US", "CA"])].copy()
    us_ph = label_epidemic_phases(us_sub, "admissions")
    assert set(us_ph["epi_phase"]).issubset(set(ALL_PHASES))
    for reg in ("US", "CA"):
        counts = us_ph.loc[us_ph["region"] == reg, "epi_phase"].value_counts()
        assert counts.get(PHASE_PEAK, 0) > 0
        assert counts.get(PHASE_BASELINE, 0) > 0

    who = pd.read_parquet(REPO_ROOT / "data" / "processed" / "who_europe_armenia_panel.parquet")
    arm = who.loc[who["region"] == "ARM"].copy()
    arm_ph = label_epidemic_phases(arm, "sari")
    assert set(arm_ph["epi_phase"]).issubset(set(ALL_PHASES))
    assert arm_ph.loc[arm_ph["epi_phase"] == PHASE_PEAK].shape[0] > 0
