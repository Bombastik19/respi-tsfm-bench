"""Checkpointed CLI runner for Phase 3 mandatory CPU baselines.

Saves each (tier, target, model, covariate_set, max_history_weeks) prediction table
atomically to `results/predictions/*.parquet` (or `results/predictions_dry_run/` with
`--dry-run`) and skips already-completed valid checkpoints on resume.

Usage:
    # Fast local verification (2 rolling origins across US & WHO):
    python src/models/run_baselines.py --dry-run

    # Full Phase 3 loop (e.g. on Kaggle CPU):
    python src/models/run_baselines.py --n-jobs -1

    # Subset / resume example:
    python src/models/run_baselines.py --tier us --models seasonal_naive,lgbm,lgbm_scarcity
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python src/models/run_baselines.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd

from src.eval.metrics import score_predictions_df
from src.eval.splits import ALL_HORIZONS, PRIMARY_HORIZONS, SECONDARY_HORIZONS, get_rolling_origins
from src.models.classical import run_autoets, run_harmonic_arimax
from src.models.common import (
    DEFAULT_PREDICTIONS_DIR,
    DRY_RUN_PREDICTIONS_DIR,
    PROCESSED_DIR,
    SCARCITY_WINDOWS,
    TARGET_SPECS,
    checkpoint_path,
    compute_region_scales,
    is_checkpoint_valid,
    save_checkpoint_atomic,
)
from src.models.flusight_ensemble import run_flusight_ensemble
from src.models.lgbm_quantile import run_lgbm_quantile
from src.models.naive_baselines import run_flat_persistence, run_seasonal_naive

ALL_MODEL_KEYS = (
    "seasonal_naive",
    "flat_persistence",
    "autoets",
    "arimax",
    "lgbm",
    "lgbm_scarcity",
    "flusight_ensemble",
)

DRY_RUN_ORIGINS = [pd.Timestamp("2024-01-06"), pd.Timestamp("2025-01-04")]


def _select_origins(
    panel_df: pd.DataFrame,
    *,
    split: str,
    dry_run: bool,
    flusight_ref: pd.DataFrame | None = None,
) -> pd.DataFrame:
    origins = get_rolling_origins(panel_df, split=split, flusight_ensemble_df=flusight_ref)
    if dry_run:
        origins = origins.loc[origins["origin_date"].isin(DRY_RUN_ORIGINS)].copy().reset_index(drop=True)
        if len(origins) != len(DRY_RUN_ORIGINS):
            raise RuntimeError(
                f"Expected {len(DRY_RUN_ORIGINS)} dry-run origins {[d.date().isoformat() for d in DRY_RUN_ORIGINS]}, "
                f"found {[d.date().isoformat() for d in origins['origin_date']]}"
            )
    return origins


def _build_jobs(
    tier_filter: str,
    model_keys: set[str],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for spec in TARGET_SPECS:
        is_us = spec["tier_arg"] == "US"
        if tier_filter == "us" and not is_us:
            continue
        if tier_filter == "who" and is_us:
            continue

        if "seasonal_naive" in model_keys:
            jobs.append({**spec, "key": "seasonal_naive", "model": "seasonal_naive_52w", "covariate_set": "univariate", "max_history_weeks": None})
        if "flat_persistence" in model_keys:
            jobs.append({**spec, "key": "flat_persistence", "model": "flat_persistence", "covariate_set": "univariate", "max_history_weeks": None})
        if "autoets" in model_keys:
            jobs.append({**spec, "key": "autoets", "model": "autoets", "covariate_set": "univariate", "max_history_weeks": None})
        if "arimax" in model_keys:
            for cov in spec["covariate_sets"]:
                jobs.append({**spec, "key": "arimax", "model": "harmonic_arimax", "covariate_set": cov, "max_history_weeks": None})
        if "lgbm" in model_keys:
            for cov in spec["covariate_sets"]:
                jobs.append({**spec, "key": "lgbm", "model": "lgbm_quantile", "covariate_set": cov, "max_history_weeks": None})
        if "lgbm_scarcity" in model_keys and spec["run_scarcity"]:
            for w in SCARCITY_WINDOWS:
                for cov in spec["covariate_sets"]:
                    jobs.append({**spec, "key": "lgbm_scarcity", "model": "lgbm_quantile", "covariate_set": cov, "max_history_weeks": w})
        if "flusight_ensemble" in model_keys and is_us:
            jobs.append({**spec, "key": "flusight_ensemble", "model": "flusight_ensemble", "covariate_set": "reference", "max_history_weeks": None})
    return jobs


def _run_job(
    job: dict[str, Any],
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    flusight_ref: pd.DataFrame | None,
    *,
    n_jobs: int,
) -> pd.DataFrame:
    key = job["key"]
    common_kw = {
        "tier": job["tier"],
        "target_col": job["target_col"],
        "tier_arg": job["tier_arg"],
        "horizons": ALL_HORIZONS,
        "is_rate_target": job["is_rate_target"],
    }
    if key == "seasonal_naive":
        return run_seasonal_naive(panel_df, origins_df, **common_kw)
    if key == "flat_persistence":
        return run_flat_persistence(panel_df, origins_df, **common_kw)
    if key == "autoets":
        return run_autoets(panel_df, origins_df, n_jobs=n_jobs, **common_kw)
    if key == "arimax":
        return run_harmonic_arimax(panel_df, origins_df, covariate_set=job["covariate_set"], n_jobs=n_jobs, **common_kw)
    if key in ("lgbm", "lgbm_scarcity"):
        return run_lgbm_quantile(
            panel_df,
            origins_df,
            covariate_set=job["covariate_set"],
            max_history_weeks=job["max_history_weeks"],
            n_jobs=n_jobs,
            **common_kw,
        )
    if key == "flusight_ensemble":
        assert flusight_ref is not None
        return run_flusight_ensemble(panel_df, flusight_ref, origins_df)
    raise ValueError(f"Unknown job key: {key!r}")


def _score_and_summarize(
    results: list[tuple[dict[str, Any], pd.DataFrame, float]],
    panels: dict[str, pd.DataFrame],
    origins_map: dict[str, pd.DataFrame],
    output_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for job, df, elapsed in results:
        tier = job["tier"]
        target_col = job["target_col"]
        panel = panels[job["panel_file"]]
        scales = compute_region_scales(panel, target_col)
        o_map = dict(zip(pd.to_datetime(origins_map[job["panel_file"]]["origin_date"]), origins_map[job["panel_file"]]["split"]))
        work = df.copy()
        work["split"] = work["origin_date"].map(o_map).fillna("retrospective")

        horizon_groups = [("h1_4", PRIMARY_HORIZONS)]
        if job["key"] != "flusight_ensemble":
            horizon_groups.append(("h5_8", SECONDARY_HORIZONS))

        for h_label, h_set in horizon_groups:
            sub = work.loc[work["horizon"].isin(h_set)].copy()
            if sub.empty:
                continue
            sc = score_predictions_df(sub, scales=scales)
            rec = sc.iloc[0].to_dict()
            hist_lbl = f"{job['max_history_weeks']}w" if job["max_history_weeks"] is not None else "full"
            rec.update(
                {
                    "tier": tier,
                    "target": target_col,
                    "model": job["model"],
                    "covariate_set": job["covariate_set"],
                    "history": hist_lbl,
                    "horizon_group": h_label,
                    "runtime_s": round(elapsed, 2),
                }
            )
            rows.append(rec)

    if not rows:
        return pd.DataFrame()

    cols = [
        "tier",
        "target",
        "model",
        "covariate_set",
        "history",
        "horizon_group",
        "n",
        "wis",
        "mae",
        "mase",
        "cov_80",
        "width_80",
        "cov_50_interp",
        "runtime_s",
    ]
    lb = pd.DataFrame(rows)
    keep_cols = [c for c in cols if c in lb.columns]
    lb = lb[keep_cols].sort_values(["tier", "horizon_group", "wis"]).reset_index(drop=True)

    out_csv = output_dir / "baseline_leaderboard.csv"
    lb.to_csv(out_csv, index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("BASELINE LEADERBOARD (SEPARATED BY TIER & TARGET — NEVER POOLED)")
    print("=" * 100)
    for (tier, hg), grp in lb.groupby(["tier", "horizon_group"], sort=True):
        print(f"\n[{tier} | {hg}]")
        print(grp.drop(columns=["tier", "target", "horizon_group"]).to_string(index=False))

    # Gate 3 check on Tier 1 US primary horizon (h1_4)
    us_h14 = lb.loc[(lb["tier"] == "tier1_us") & (lb["horizon_group"] == "h1_4") & (lb["history"] == "full")]
    sn = us_h14.loc[us_h14["model"] == "seasonal_naive_52w", "wis"]
    lg = us_h14.loc[us_h14["model"] == "lgbm_quantile", "wis"]
    if not sn.empty and not lg.empty:
        sn_wis = float(sn.iloc[0])
        best_lg_wis = float(lg.min())
        best_lg_cov = us_h14.loc[us_h14["model"] == "lgbm_quantile"].sort_values("wis").iloc[0]["covariate_set"]
        status = "PASS" if best_lg_wis < sn_wis else "FAIL"
        print(
            f"\n[GATE 3 CHECK | US h1_4] Best LightGBM ({best_lg_cov}) WIS={best_lg_wis:.2f} "
            f"vs Seasonal Naive WIS={sn_wis:.2f} -> {status}"
        )

    print(f"\nSaved leaderboard CSV: {out_csv}")
    return lb


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 mandatory CPU baselines with atomic checkpointing.")
    parser.add_argument("--dry-run", action="store_true", help="Run only 2 rolling origins to verify speed & schema.")
    parser.add_argument("--tier", choices=["all", "us", "who"], default="all")
    parser.add_argument(
        "--models",
        default=",".join(ALL_MODEL_KEYS),
        help=f"Comma-separated subset of: {','.join(ALL_MODEL_KEYS)}",
    )
    parser.add_argument("--split", choices=["retrospective", "prospective", "all"], default="all")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--force", action="store_true", help="Recompute even if valid checkpoint exists.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    model_keys = {m.strip() for m in args.models.split(",") if m.strip()}
    unknown = model_keys - set(ALL_MODEL_KEYS)
    if unknown:
        raise SystemExit(f"Unknown model keys: {sorted(unknown)}. Valid: {ALL_MODEL_KEYS}")

    output_dir = args.output_dir or (DRY_RUN_PREDICTIONS_DIR if args.dry_run else DEFAULT_PREDICTIONS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load panels & FluSight reference once
    panels: dict[str, pd.DataFrame] = {}
    if args.tier in ("all", "us"):
        panels["us_weekly_panel.parquet"] = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    if args.tier in ("all", "who"):
        panels["who_europe_armenia_panel.parquet"] = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")

    flusight_ref = None
    if args.tier in ("all", "us") and "flusight_ensemble" in model_keys:
        flusight_ref = pd.read_parquet(PROCESSED_DIR / "flusight_ensemble_reference.parquet")

    origins_map: dict[str, pd.DataFrame] = {}
    for pfile, pdf in panels.items():
        ref = flusight_ref if pfile == "us_weekly_panel.parquet" else None
        origins_map[pfile] = _select_origins(pdf, split=args.split, dry_run=args.dry_run, flusight_ref=ref)
        print(
            f"[ORIGINS] {pfile}: {len(origins_map[pfile])} origins "
            f"({origins_map[pfile]['origin_date'].min().date()} .. {origins_map[pfile]['origin_date'].max().date()})"
        )

    jobs = _build_jobs(args.tier, model_keys)
    print(f"[RUN] Mode={'DRY-RUN (2 origins)' if args.dry_run else 'FULL'} | Jobs={len(jobs)} | Output={output_dir}\n")

    results: list[tuple[dict[str, Any], pd.DataFrame, float]] = []
    t_all = time.perf_counter()
    for i, job in enumerate(jobs, start=1):
        pfile = job["panel_file"]
        pdf = panels[pfile]
        odf = origins_map[pfile]
        expected_n = len(odf)
        if job["key"] == "flusight_ensemble":
            expected_n = int(odf["is_flusight_origin"].sum())

        out_path = checkpoint_path(
            output_dir,
            tier=job["tier"],
            target_col=job["target_col"],
            model=job["model"],
            covariate_set=job["covariate_set"],
            max_history_weeks=job["max_history_weeks"],
        )
        label = out_path.name
        if not args.force and is_checkpoint_valid(out_path, expected_origins=expected_n):
            print(f"  [{i:2d}/{len(jobs)}] [SKIP valid checkpoint] {label}")
            df = pd.read_parquet(out_path)
            results.append((job, df, 0.0))
            continue

        t0 = time.perf_counter()
        df = _run_job(job, pdf, odf, flusight_ref, n_jobs=args.n_jobs)
        elapsed = time.perf_counter() - t0
        save_checkpoint_atomic(df, out_path)
        print(f"  [{i:2d}/{len(jobs)}] [DONE {elapsed:6.2f}s | {len(df):6,} rows] {label}")
        results.append((job, df, elapsed))

    total_elapsed = time.perf_counter() - t_all
    print(f"\nCompleted {len(results)} jobs in {total_elapsed:.2f}s.")
    _score_and_summarize(results, panels, origins_map, output_dir)


if __name__ == "__main__":
    main()
