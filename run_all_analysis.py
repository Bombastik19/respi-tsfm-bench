"""One-command end-to-end reproduction pipeline for respi-tsfm-bench.

Executes all post-inference analysis stages from saved prediction Parquets
(results/predictions/*.parquet) and backfill Parquets (results/backfill/*.parquet):

  1. Gate 4 validation & unified separated leaderboards (src/analysis/gate4_leaderboard.py)
  2. Adaptive Conformal Inference (ACI) calibration       (src/models/aci.py)
  3. 2025–2026 real-time as_of backfill penalty summary  (src/analysis/backfill_test.py)
  4. Paired HAC DM / Wilcoxon / bootstrap + BH-FDR tests  (src/analysis/stats_tests.py)
  5. Clinical error analysis dossier (US + ARM + WHO)     (src/analysis/error_analysis.py)
  6. Publication figures (PDF+PNG) & LaTeX/MD tables      (src/analysis/make_figures.py)

Usage:
  python run_all_analysis.py --skip-backfill-fetch   # 100% offline reproduction
  python run_all_analysis.py                         # default (uses cached snapshots)
  python run_all_analysis.py --skip-aci              # faster rerun when ACI exists
  python run_all_analysis.py --verify-only           # verify all expected outputs exist
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

EXPECTED_OUTPUTS: list[str] = [
    # Gate 4 leaderboards
    "results/gate4_unified_leaderboard.csv",
    "results/gate4_armenia_leaderboard.csv",
    # ACI summaries
    "results/aci_summary_overall.csv",
    "results/aci_summary_by_phase.csv",
    "results/aci_summary_by_quartile.csv",
    # Backfill summary
    "results/backfill_penalty_summary.csv",
    # Phase 6 statistical tables & clinical error dossier
    "results/tables/stats_tier1_us_overall.csv",
    "results/tables/stats_tier1_us_by_phase.csv",
    "results/tables/stats_tier2_who_overall.csv",
    "results/tables/stats_tier2_armenia_only.csv",
    "results/tables/prospective_vs_retrospective_rankings.csv",
    "results/tables/clinical_error_dossier.csv",
    "results/tables/clinical_error_dossier.md",
    # Phase 7 tables & supporting CSVs
    "results/tables/table1_us_leaderboard.md",
    "results/tables/table1_us_leaderboard.tex",
    "results/tables/table2_tier2_and_deployment.md",
    "results/tables/table2_tier2_and_deployment.tex",
    "results/tables/tier1_us_by_phase_summary.csv",
    "results/tables/tier1_us_by_quartile_summary.csv",
    # Phase 7 figures (PDF + 300-DPI PNG)
    "results/figures/fig1_us_leaderboard.pdf",
    "results/figures/fig1_us_leaderboard.png",
    "results/figures/fig2_turning_points_and_equity.pdf",
    "results/figures/fig2_turning_points_and_equity.png",
    "results/figures/fig3_aci_calibration.pdf",
    "results/figures/fig3_aci_calibration.png",
    "results/figures/fig4_scarcity_and_backfill.pdf",
    "results/figures/fig4_scarcity_and_backfill.png",
    "results/figures/fig5_armenia_transfer_and_errors.pdf",
    "results/figures/fig5_armenia_transfer_and_errors.png",
    # Consolidated LaTeX tables
    "manuscript/tables_latex.tex",
]


def verify_outputs() -> bool:
    missing: list[str] = []
    empty: list[str] = []
    for rel in EXPECTED_OUTPUTS:
        p = REPO_ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif p.stat().st_size == 0:
            empty.append(rel)

    print("=" * 80)
    print(f"ARTIFACT VERIFICATION: {len(EXPECTED_OUTPUTS) - len(missing) - len(empty)}/{len(EXPECTED_OUTPUTS)} OK")
    print("=" * 80)
    if missing:
        print("MISSING:")
        for rel in missing:
            print(f"  - {rel}")
    if empty:
        print("EMPTY (0 bytes):")
        for rel in empty:
            print(f"  - {rel}")
    if not missing and not empty:
        print("All expected Gate 4, ACI, backfill, Phase 6, and Phase 7 artifacts exist and are non-empty.")
        return True
    return False


def _resolve_python() -> str:
    """Use active interpreter if dependencies are present; fall back to local .venv."""
    if importlib.util.find_spec("epiweeks") is not None:
        return sys.executable
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        print(
            f"[INFO] Active interpreter ({sys.executable}) is missing project dependencies; "
            f"using {venv_py} instead."
        )
        return str(venv_py)
    return sys.executable


def _run_stage(name: str, rel_script: str, extra_args: list[str], env: dict[str, str], python_exe: str) -> float:
    cmd = [python_exe, str(REPO_ROOT / rel_script), *extra_args]
    print(f"\n>>> [{name}] Running: {' '.join([rel_script, *extra_args])}")
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"<<< [{name}] Completed in {dt:.2f}s")
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-command reproduction pipeline for respi-tsfm-bench (Gate 4 → Phase 7)."
    )
    parser.add_argument(
        "--skip-backfill-fetch",
        action="store_true",
        help="Run backfill summary strictly offline from results/backfill/*.parquet (--summarize-only).",
    )
    parser.add_argument(
        "--skip-aci",
        action="store_true",
        help="Skip re-running ACI calibration when calibrated outputs already exist.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip execution and only verify all expected output artifacts exist and are non-empty.",
    )
    args = parser.parse_args()

    if args.verify_only:
        ok = verify_outputs()
        raise SystemExit(0 if ok else 1)

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    stages: list[tuple[str, str, list[str]]] = [
        ("1/6 Gate 4 Validation & Leaderboards", "src/analysis/gate4_leaderboard.py", []),
    ]
    if not args.skip_aci:
        stages.append(("2/6 ACI Calibration", "src/models/aci.py", []))
    else:
        print(">>> [2/6 ACI Calibration] Skipped (--skip-aci)")

    if args.skip_backfill_fetch:
        stages.append(
            (
                "3/6 Backfill Penalty Summary (offline)",
                "src/analysis/backfill_test.py",
                ["--season", "2025-2026", "--summarize-only"],
            )
        )
    else:
        stages.append(
            (
                "3/6 Backfill Stress Test & Summary",
                "src/analysis/backfill_test.py",
                ["--season", "2025-2026", "--models", "lgbm"],
            )
        )

    stages.extend(
        [
            ("4/6 Statistical Tests (DM/Wilcoxon/BH-FDR)", "src/analysis/stats_tests.py", []),
            ("5/6 Clinical Error Analysis Dossier", "src/analysis/error_analysis.py", []),
            ("6/6 Publication Figures & LaTeX Tables", "src/analysis/make_figures.py", []),
        ]
    )

    python_exe = _resolve_python()
    total_t0 = time.perf_counter()
    timings: list[tuple[str, float]] = []
    for name, script, extra in stages:
        dt = _run_stage(name, script, extra, env, python_exe)
        timings.append((name, dt))

    total_dt = time.perf_counter() - total_t0
    print("\n" + "=" * 80)
    print(f"PIPELINE TIMING SUMMARY (Total: {total_dt:.2f}s)")
    print("=" * 80)
    for name, dt in timings:
        print(f"  {name:<46} {dt:7.2f}s")

    ok = verify_outputs()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
