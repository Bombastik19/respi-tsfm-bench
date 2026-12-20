"""Checkpointed GPU runner for Phase 4 zero-shot time-series foundation models.

Models (22 prediction Parquet files total across Tier 1 US + Tier 2 WHO):
  - timesfm25 (`google/timesfm-2.5-200m-pytorch`, Apache-2.0): univariate only (4 files)
  - timesfm3  (`google/timesfm-3.0-pytorch`, non-commercial): 3 tiers US / 2 tiers WHO (9 files)
  - chronos2  (`amazon/chronos-2`, Apache-2.0): 3 tiers US / 2 tiers WHO (9 files)

Verified package compatibility:
  Both `timesfm25` (`TimesFM_2p5_200M_torch`) and `timesfm3` (`TimesFM3Forecaster`)
  coexist cleanly in `timesfm>=3.0.0` (tested on `timesfm==3.0.2`), alongside
  `chronos-forecasting>=2.0.0`. All three models are lazily imported and cleanly
  isolated behind `--models` with full GPU memory teardown between models.

Usage (Kaggle T4 / Colab T4):
    python src/models/run_tsfm.py --dry-run
    python src/models/run_tsfm.py --models timesfm25
    python src/models/run_tsfm.py --models timesfm3
    python src/models/run_tsfm.py --models chronos2
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python src/models/run_tsfm.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from src.eval.metrics import DECILE_COLS, DECILE_LEVELS, score_predictions_df, validate_predictions_df
from src.eval.splits import (
    ALL_HORIZONS,
    PRIMARY_HORIZONS,
    SECONDARY_HORIZONS,
    _load_holiday_lookup,
    extract_evaluation_targets,
    get_rolling_origins,
    slice_origin_window,
)
from src.models.common import (
    DEFAULT_PREDICTIONS_DIR,
    DRY_RUN_PREDICTIONS_DIR,
    PROCESSED_DIR,
    TARGET_SPECS,
    checkpoint_path,
    compute_region_scales,
    finalize_predictions_df,
    is_checkpoint_valid,
    save_checkpoint_atomic,
)
from src.models.tsfm_inputs import (
    build_chronos2_inputs,
    build_timesfm25_inputs,
    build_timesfm3_inputs,
    postprocess_tsfm_quantiles,
)

ALL_TSFM_KEYS = ("timesfm25", "timesfm3", "chronos2")
MODEL_NAMES = {
    "timesfm25": "timesfm_2p5",
    "timesfm3": "timesfm_3p0",
    "chronos2": "chronos_2",
}
DRY_RUN_ORIGINS = [pd.Timestamp("2024-01-06"), pd.Timestamp("2025-01-04")]


def build_tsfm_jobs(tier_filter: str, model_keys: set[str]) -> list[dict[str, Any]]:
    """Build deterministic list of Phase 4 TSFM inference jobs (max 22 jobs)."""
    jobs: list[dict[str, Any]] = []
    for key in ("timesfm25", "timesfm3", "chronos2"):
        if key not in model_keys:
            continue
        model_name = MODEL_NAMES[key]
        for spec in TARGET_SPECS:
            is_us = spec["tier_arg"] == "US"
            if tier_filter == "us" and not is_us:
                continue
            if tier_filter == "who" and is_us:
                continue
            cov_sets = ("univariate",) if key == "timesfm25" else spec["covariate_sets"]
            for cov in cov_sets:
                jobs.append({**spec, "key": key, "model": model_name, "covariate_set": cov})
    return jobs


def _resolve_device(device_arg: str) -> str:
    import torch

    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def _reset_peak_vram(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _get_peak_vram_mb(device: str) -> float:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1)
    return 0.0


def _free_gpu(obj: Any) -> None:
    del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _select_origins(panel_df: pd.DataFrame, *, split: str, dry_run: bool) -> pd.DataFrame:
    origins = get_rolling_origins(panel_df, split=split)
    if dry_run:
        origins = origins.loc[origins["origin_date"].isin(DRY_RUN_ORIGINS)].copy().reset_index(drop=True)
        if len(origins) != len(DRY_RUN_ORIGINS):
            raise RuntimeError(
                f"Expected dry-run origins {[d.date().isoformat() for d in DRY_RUN_ORIGINS]}, "
                f"got {[d.date().isoformat() for d in origins['origin_date']]}"
            )
    return origins


def _load_timesfm25(batch_size: int) -> Any:
    import timesfm

    print("[LOAD] google/timesfm-2.5-200m-pytorch (torch_compile=False for T4 stability) ...")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
        torch_compile=False,
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=512,
            max_horizon=64,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
            per_core_batch_size=batch_size,
        )
    )
    return model


def _load_timesfm3(device: str, batch_size: int) -> Any:
    import timesfm

    hf_token = os.environ.get("HF_TOKEN") or None
    print(f"[LOAD] google/timesfm-3.0-pytorch (device={device}, batch_size={batch_size}) ...")
    return timesfm.TimesFM3Forecaster.from_pretrained(
        "google/timesfm-3.0-pytorch",
        device=device,
        per_core_batch_size=batch_size,
        token=hf_token,
    )


def _load_chronos2(device: str) -> Any:
    from chronos import Chronos2Pipeline

    print(f"[LOAD] amazon/chronos-2 (device_map={device}) ...")
    return Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map=device,
    )


def _run_timesfm25_job(
    model: Any,
    job: dict[str, Any],
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    hol_lookup: dict[tuple[str, int], int],
) -> pd.DataFrame:
    horizon_list = ALL_HORIZONS
    max_h = max(horizon_list)
    pred_rows: list[dict[str, Any]] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(panel_df, orig_ts, tier=job["tier_arg"], horizons=horizon_list, holiday_lookup=hol_lookup)
        regions, contexts = build_timesfm25_inputs(slc, target_col=job["target_col"])
        if not regions:
            continue
        _pt_fc, q_fc = model.forecast(horizon=max_h, inputs=contexts)
        # TimesFM 2.5 quantile_forecast shape: (B, H, 10) -> index 0 is mean, 1:10 are q0.1..q0.9
        q_arr = np.asarray(q_fc, dtype=np.float64)
        if q_arr.ndim != 3 or q_arr.shape[2] < 10:
            raise ValueError(f"Unexpected TimesFM 2.5 quantile_forecast shape: {q_arr.shape}")
        q_deciles = q_arr[:, :max_h, 1:10]
        q_deciles = postprocess_tsfm_quantiles(q_deciles, is_rate_target=job["is_rate_target"])

        for i, reg in enumerate(regions):
            for h in horizon_list:
                rec: dict[str, Any] = {"region": reg, "origin_date": orig_ts, "horizon": h}
                for j, col in enumerate(DECILE_COLS):
                    rec[col] = float(q_deciles[i, h - 1, j])
                pred_rows.append(rec)

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], job["target_col"], horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model=job["model"],
        tier=job["tier"],
        covariate_set=job["covariate_set"],
        is_rate_target=job["is_rate_target"],
    )


def _run_timesfm3_job(
    model: Any,
    job: dict[str, Any],
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    hol_lookup: dict[tuple[str, int], int],
) -> pd.DataFrame:
    horizon_list = ALL_HORIZONS
    max_h = max(horizon_list)
    pred_rows: list[dict[str, Any]] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(panel_df, orig_ts, tier=job["tier_arg"], horizons=horizon_list, holiday_lookup=hol_lookup)
        regions, contexts, po_list, pf_list = build_timesfm3_inputs(
            slc,
            target_col=job["target_col"],
            covariate_set=job["covariate_set"],
            horizons=horizon_list,
        )
        if not regions:
            continue
        outputs = list(
            model.predict_batch(
                contexts=contexts,
                horizon=max_h,
                past_only_covariates=po_list,
                past_future_covariates=pf_list,
                ts_ids=regions,
                return_quantiles=True,
                make_positive=True,
                sort_quantiles=True,
                padding_mode="none",
            )
        )
        for reg, out in zip(regions, outputs):
            if out.quantiles is None:
                raise RuntimeError(f"TimesFM 3.0 returned quantiles=None for {reg} @ {orig_ts.date()}")
            q_raw = np.asarray(out.quantiles, dtype=np.float64)
            if q_raw.shape != (max_h, 9):
                raise ValueError(f"Expected TimesFM 3.0 quantiles shape ({max_h}, 9), got {q_raw.shape}")
            q_deciles = postprocess_tsfm_quantiles(q_raw, is_rate_target=job["is_rate_target"])
            for h in horizon_list:
                rec: dict[str, Any] = {"region": reg, "origin_date": orig_ts, "horizon": h}
                for j, col in enumerate(DECILE_COLS):
                    rec[col] = float(q_deciles[h - 1, j])
                pred_rows.append(rec)

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], job["target_col"], horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model=job["model"],
        tier=job["tier"],
        covariate_set=job["covariate_set"],
        is_rate_target=job["is_rate_target"],
    )


def _extract_chronos_quantile_cols(pred_df: pd.DataFrame) -> np.ndarray:
    """Defensively extract deciles 0.1..0.9 whether column labels are strings or floats."""
    col_list = []
    for tau in DECILE_LEVELS:
        str_key = f"{tau:.1f}"
        if str_key in pred_df.columns:
            col_list.append(str_key)
        elif tau in pred_df.columns:
            col_list.append(tau)
        elif str(tau) in pred_df.columns:
            col_list.append(str(tau))
        else:
            raise KeyError(f"Chronos-2 output missing quantile column {tau!r}; found: {list(pred_df.columns)}")
    return pred_df[col_list].to_numpy(dtype=np.float64)


def _run_chronos2_job(
    pipeline: Any,
    job: dict[str, Any],
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    hol_lookup: dict[tuple[str, int], int],
    *,
    batch_size: int,
) -> pd.DataFrame:
    horizon_list = ALL_HORIZONS
    max_h = max(horizon_list)
    pred_rows: list[dict[str, Any]] = []

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(panel_df, orig_ts, tier=job["tier_arg"], horizons=horizon_list, holiday_lookup=hol_lookup)
        regions, context_df, future_df = build_chronos2_inputs(
            slc,
            target_col=job["target_col"],
            covariate_set=job["covariate_set"],
            horizons=horizon_list,
        )
        if not regions:
            continue
        # STRICTLY single-origin call so Chronos-2 group attention cannot leak across origins.
        pred_df = pipeline.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=max_h,
            quantile_levels=list(DECILE_LEVELS),
            id_column="region",
            timestamp_column="week_end",
            target="target",
            batch_size=batch_size,
        )
        q_mat = postprocess_tsfm_quantiles(_extract_chronos_quantile_cols(pred_df), is_rate_target=job["is_rate_target"])
        pred_work = pred_df[["region", "week_end"]].copy()
        pred_work["week_end"] = pd.to_datetime(pred_work["week_end"])
        pred_work["horizon"] = ((pred_work["week_end"] - orig_ts).dt.days // 7).astype(int)
        for j, col in enumerate(DECILE_COLS):
            pred_work[col] = q_mat[:, j]
        pred_work["origin_date"] = orig_ts
        pred_work = pred_work.loc[pred_work["horizon"].isin(horizon_list)]
        pred_rows.extend(pred_work[["region", "origin_date", "horizon", *DECILE_COLS]].to_dict("records"))

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], job["target_col"], horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model=job["model"],
        tier=job["tier"],
        covariate_set=job["covariate_set"],
        is_rate_target=job["is_rate_target"],
    )


def _print_combined_leaderboard(
    output_dir: Path,
    panels: dict[str, pd.DataFrame],
    origins_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Validate & score ALL Parquet predictions in output_dir separated strictly by tier/split/horizon."""
    parquets = sorted(output_dir.glob("*.parquet"))
    if not parquets:
        return pd.DataFrame()

    tier_to_panel = {s["tier"]: (s["panel_file"], s["target_col"]) for s in TARGET_SPECS}
    rows: list[dict[str, Any]] = []

    for p in parquets:
        df = pd.read_parquet(p)
        try:
            validate_predictions_df(df)
        except Exception as exc:  # noqa: BLE001
            print(f"  [SKIP invalid parquet in leaderboard] {p.name}: {exc}")
            continue
        tier = str(df["tier"].iloc[0])
        if tier not in tier_to_panel:
            continue
        pfile, tcol = tier_to_panel[tier]
        if pfile not in panels:
            continue
        panel = panels[pfile]
        scales = compute_region_scales(panel, tcol)
        o_map = dict(zip(pd.to_datetime(origins_map[pfile]["origin_date"]), origins_map[pfile]["split"]))
        df["split"] = pd.to_datetime(df["origin_date"]).map(o_map)
        hist_tag = "full"
        if "__hist" in p.stem:
            hist_tag = p.stem.split("__hist", 1)[1]

        model_name = str(df["model"].iloc[0])
        cov_set = str(df["covariate_set"].iloc[0])
        for split_val, s_grp in df.dropna(subset=["split"]).groupby("split", sort=True):
            for h_lbl, h_set in (("h1_4", PRIMARY_HORIZONS), ("h5_8", SECONDARY_HORIZONS)):
                sub = s_grp.loc[s_grp["horizon"].isin(h_set)].copy()
                if tier == "tier1_us":
                    sub = sub.loc[sub["region"] != "US"]
                if sub.empty:
                    continue
                sc = score_predictions_df(sub, scales=scales).iloc[0].to_dict()
                rows.append(
                    {
                        "tier": tier,
                        "split": split_val,
                        "horizon_group": h_lbl,
                        "model": model_name,
                        "covariate_set": cov_set,
                        "history": hist_tag,
                        "n": int(sc["n"]),
                        "wis": sc["wis"],
                        "mae": sc["mae"],
                        "mase": sc.get("mase", float("nan")),
                        "cov_80": sc["cov_80"],
                        "width_80": sc["width_80"],
                    }
                )

    if not rows:
        return pd.DataFrame()
    lb = pd.DataFrame(rows).sort_values(["tier", "split", "horizon_group", "wis"]).reset_index(drop=True)
    out_csv = output_dir / "combined_leaderboard.csv"
    lb.to_csv(out_csv, index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("COMBINED LEADERBOARD (TIER & SPLIT STRICTLY SEPARATED — NEVER POOLED)")
    print("=" * 100)
    for (tier, split_val, hg), grp in lb.groupby(["tier", "split", "horizon_group"], sort=True):
        print(f"\n[{tier} | {split_val} | {hg}]")
        print(grp.drop(columns=["tier", "split", "horizon_group"]).to_string(index=False))
    print(f"\nSaved combined leaderboard: {out_csv}")
    return lb


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpointed GPU runner for TimesFM 2.5, TimesFM 3.0, and Chronos-2.")
    parser.add_argument("--dry-run", action="store_true", help="Run only 2 rolling origins into results/predictions_dry_run/.")
    parser.add_argument(
        "--models",
        default=",".join(ALL_TSFM_KEYS),
        help=f"Comma-separated subset of: {','.join(ALL_TSFM_KEYS)}",
    )
    parser.add_argument("--tier", choices=["all", "us", "who"], default="all")
    parser.add_argument("--split", choices=["retrospective", "prospective", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--force", action="store_true", help="Recompute even if valid checkpoint exists.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    model_keys = {m.strip() for m in args.models.split(",") if m.strip()}
    unknown = model_keys - set(ALL_TSFM_KEYS)
    if unknown:
        raise SystemExit(f"Unknown model keys: {sorted(unknown)}. Valid: {ALL_TSFM_KEYS}")

    output_dir = args.output_dir or (DRY_RUN_PREDICTIONS_DIR if args.dry_run else DEFAULT_PREDICTIONS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    hol_lookup = _load_holiday_lookup()

    panels: dict[str, pd.DataFrame] = {}
    if args.tier in ("all", "us"):
        panels["us_weekly_panel.parquet"] = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    if args.tier in ("all", "who"):
        panels["who_europe_armenia_panel.parquet"] = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")

    origins_map: dict[str, pd.DataFrame] = {}
    for pfile, pdf in panels.items():
        origins_map[pfile] = _select_origins(pdf, split=args.split, dry_run=args.dry_run)
        print(
            f"[ORIGINS] {pfile}: {len(origins_map[pfile])} origins "
            f"({origins_map[pfile]['origin_date'].min().date()} .. {origins_map[pfile]['origin_date'].max().date()})"
        )

    all_jobs = build_tsfm_jobs(args.tier, model_keys)
    print(f"[RUN] Mode={'DRY-RUN (2 origins)' if args.dry_run else 'FULL'} | Device={device} | Jobs={len(all_jobs)} | Output={output_dir}\n")

    runtime_rows: list[dict[str, Any]] = []
    for key in ("timesfm25", "timesfm3", "chronos2"):
        if key not in model_keys:
            continue
        group_jobs = [j for j in all_jobs if j["key"] == key]
        pending_jobs = []
        for job in group_jobs:
            out_path = checkpoint_path(
                output_dir,
                tier=job["tier"],
                target_col=job["target_col"],
                model=job["model"],
                covariate_set=job["covariate_set"],
            )
            expected_n = len(origins_map[job["panel_file"]])
            if not args.force and is_checkpoint_valid(out_path, expected_origins=expected_n):
                print(f"  [SKIP valid checkpoint] {out_path.name}")
            else:
                pending_jobs.append((job, out_path))

        if not pending_jobs:
            print(f"[DONE] All {key} checkpoints already complete.")
            continue

        # Load each foundation model strictly once, run its pending jobs, then free VRAM.
        if key == "timesfm25":
            model_obj = _load_timesfm25(args.batch_size)
        elif key == "timesfm3":
            model_obj = _load_timesfm3(device, args.batch_size)
        else:
            model_obj = _load_chronos2(device)

        try:
            for job, out_path in pending_jobs:
                _reset_peak_vram(device)
                t0 = time.perf_counter()
                pdf = panels[job["panel_file"]]
                odf = origins_map[job["panel_file"]]
                if key == "timesfm25":
                    df = _run_timesfm25_job(model_obj, job, pdf, odf, hol_lookup)
                elif key == "timesfm3":
                    df = _run_timesfm3_job(model_obj, job, pdf, odf, hol_lookup)
                else:
                    df = _run_chronos2_job(model_obj, job, pdf, odf, hol_lookup, batch_size=args.batch_size)
                elapsed = time.perf_counter() - t0
                peak_mb = _get_peak_vram_mb(device)
                save_checkpoint_atomic(df, out_path)
                print(f"  [DONE {elapsed:6.2f}s | peak={peak_mb:6.1f} MB | {len(df):6,} rows] {out_path.name}")
                runtime_rows.append(
                    {
                        "file": out_path.name,
                        "model": job["model"],
                        "tier": job["tier"],
                        "covariate_set": job["covariate_set"],
                        "n_origins": int(df["origin_date"].nunique()),
                        "n_rows": int(len(df)),
                        "runtime_s": round(elapsed, 2),
                        "peak_vram_mb": peak_mb,
                        "device": device,
                    }
                )
        finally:
            _free_gpu(model_obj)

    if runtime_rows:
        rt_path = output_dir / "tsfm_runtime_metrics.csv"
        rt_df = pd.DataFrame(runtime_rows)
        if rt_path.exists():
            prev = pd.read_csv(rt_path)
            rt_df = pd.concat([prev, rt_df], ignore_index=True).drop_duplicates(subset=["file"], keep="last")
        rt_df.to_csv(rt_path, index=False)
        print(f"\nSaved runtime metrics: {rt_path}")

    _print_combined_leaderboard(output_dir, panels, origins_map)


if __name__ == "__main__":
    main()
