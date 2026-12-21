"""Verification tests for Phase 7 publication figures, tables, and IMRaD manuscript draft."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "results" / "figures"
TABLES_DIR = REPO_ROOT / "results" / "tables"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"

EXPECTED_FIGURES = [
    "fig1_us_leaderboard",
    "fig2_turning_points_and_equity",
    "fig3_aci_calibration",
    "fig4_scarcity_and_backfill",
    "fig5_armenia_transfer_and_errors",
]


def test_all_publication_figures_exist_and_nonempty() -> None:
    for stem in EXPECTED_FIGURES:
        for ext in ("pdf", "png"):
            path = FIGURES_DIR / f"{stem}.{ext}"
            assert path.exists(), f"Missing figure: {path}"
            assert path.stat().st_size > 5_000, f"Figure suspiciously small: {path} ({path.stat().st_size} bytes)"


def test_tables_exist_without_nan_glitches() -> None:
    for name in (
        "table1_us_leaderboard.md",
        "table1_us_leaderboard.tex",
        "table2_tier2_and_deployment.md",
        "table2_tier2_and_deployment.tex",
    ):
        p = TABLES_DIR / name
        assert p.exists(), f"Missing table: {p}"
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 500, f"Table unexpectedly short: {p}"
        # Standalone lowercase 'nan' or 'NaN' should never appear in rendered publication tables
        assert re.search(r"\bnan\b", txt, flags=re.IGNORECASE) is None, f"Found NaN token in {p}"

    t1 = (TABLES_DIR / "table1_us_leaderboard.md").read_text(encoding="utf-8")
    assert "TimesFM 3.0" in t1 and "CDC FluSight Ens." in t1
    # Strict target separation: Tier 2 WHO targets must not appear in Tier 1 Table 1
    assert "SARI" not in t1 and "FluNet" not in t1

    t2 = (TABLES_DIR / "table2_tier2_and_deployment.md").read_text(encoding="utf-8")
    assert "SARI Hospitalizations" in t2 and "ILI Cases" in t2 and "FluNet Positivity Rate" in t2
    assert "Apache-2.0" in t2 and "Non-Commercial" in t2


def test_phase_and_quartile_summary_csvs_valid() -> None:
    ph = pd.read_csv(TABLES_DIR / "tier1_us_by_phase_summary.csv")
    qt = pd.read_csv(TABLES_DIR / "tier1_us_by_quartile_summary.csv")
    assert set(ph["epi_phase"].unique()) == {
        "inter_epidemic_baseline",
        "onset_acceleration",
        "peak_window",
        "post_peak_decline",
    }
    assert set(qt["pop_quartile"].unique()) == {"Q1", "Q2", "Q3", "Q4"}
    assert ph[["wis", "mase"]].isna().sum().sum() == 0
    assert qt[["wis", "mase"]].isna().sum().sum() == 0
    # Verified turning-point complementarity from Phase 6
    tfm_onset = float(ph.loc[(ph["model"] == "timesfm_3p0") & (ph["covariate_set"] == "env_holiday_ed") & (ph["epi_phase"] == "onset_acceleration"), "wis"].iloc[0])
    fs_onset = float(ph.loc[(ph["model"] == "flusight_ensemble") & (ph["epi_phase"] == "onset_acceleration"), "wis"].iloc[0])
    assert tfm_onset < fs_onset


def test_manuscript_and_consolidated_latex_valid() -> None:
    ms_path = MANUSCRIPT_DIR / "manuscript_draft.md"
    assert ms_path.exists()
    ms = ms_path.read_text(encoding="utf-8")
    for heading in (
        "## Abstract",
        "## 1. Introduction",
        "## 2. Methods",
        "## 3. Results",
        "## 4. Discussion",
        "## Data and Code Availability",
        "## Ethics Statement",
        "## Funding and Competing Interests",
        "## Author Contributions",
        "## Model Licensing Disclosure",
        "## 5. References",
    ):
        assert heading in ms, f"Missing manuscript section: {heading}"

    assert "Taron Khachatryan" in ms
    assert "0009-0005-3107-8518" in ms
    assert "[VERIFY" not in ms, "Unresolved [VERIFY ...] marker left in manuscript_draft.md"
    assert "[REF:" not in ms, "Unresolved [REF: ...] tag left in manuscript_draft.md"
    assert "15.7%" in ms, "Expected corrected post-peak percentage (15.7%) in Discussion"

    # Verify concise structured abstract length <= 260 words
    m = re.search(r"## Abstract\n\n(.*?)\n\n---", ms, flags=re.DOTALL)
    assert m is not None, "Missing Abstract block"
    short_words = len(m.group(1).split())
    assert 150 <= short_words <= 260, f"Abstract word count out of bounds: {short_words}"

    tex_path = MANUSCRIPT_DIR / "tables_latex.tex"
    assert tex_path.exists()
    tex = tex_path.read_text(encoding="utf-8")
    assert tex.count(r"\begin{table}") == tex.count(r"\end{table}")
    assert tex.count(r"\begin{table*}") == tex.count(r"\end{table*}")
    assert (tex.count(r"\begin{table}") + tex.count(r"\begin{table*}")) == 5
