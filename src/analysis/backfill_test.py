"""1-Season Real-Time `as_of` Backfill Stress Test (`respi-tsfm-bench` Phase 5).

Constructs strictly unrevised weekly `as_of` historical snapshots for 1 full US season
(default: `2025-2026`, configurable via `--season 2024-2025|2025-2026`), feeds them into
LightGBM Quantile (CPU), TimesFM 3.0 (GPU), and/or Chronos-2 (GPU), scores against
**finalized** ground truth, and computes the exact Backfill Penalty:
    Backfill Penalty = WIS_real_time - WIS_finalized

Data sources (`--source auto`):
  1. CMU Delphi `epidatpy` V5 `epidata_snapshot` / V4 `pub_covid_hosp_state_timeseries`
     when `DELPHI_EPIDATA_KEY` is configured in `.env`.
  2. Automatic fallback to official CDC FluSight Hubverse versioned
     `target-data/time-series.parquet` (108 weekly `as_of` vintages covering BOTH
     `wk inc flu hosp` and `wk inc flu prop ed visits`) when no Delphi key is set.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.eval.metrics import DECILE_COLS, DECILE_LEVELS, decile_wis, validate_predictions_df
from src.eval.phases import label_epidemic_phases
from src.eval.splits import ALL_HORIZONS, PRIMARY_HORIZONS, _load_holiday_lookup, get_rolling_origins, slice_origin_window
from src.models.common import (
    DEFAULT_PREDICTIONS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    checkpoint_path,
    finalize_predictions_df,
    log_rate_to_count,
)
from src.models.lgbm_quantile import LGBM_PARAMS, build_lgbm_origin_features
from src.models.tsfm_inputs import build_chronos2_inputs, build_timesfm3_inputs, postprocess_tsfm_quantiles

HUBVERSE_TS_URL = "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/main/target-data/time-series.parquet"
RAW_HUBVERSE_TS = Path(_REPO_ROOT) / "data" / "raw" / "flusight_time_series_vintages.parquet"
BACKFILL_DIR = RESULTS_DIR / "backfill"


def _load_flusight_fips_map() -> dict[str, str]:
    loc_df = pd.read_csv(Path(_REPO_ROOT) / "data" / "raw" / "flusight_locations.csv", dtype={"location": str})
    return {str(r.location).zfill(2): str(r.abbreviation).strip().upper() for r in loc_df.itertuples(index=False)}


def _fetch_hubverse_vintages(force: bool = False) -> pd.DataFrame:
    if RAW_HUBVERSE_TS.exists() and not force:
        return pd.read_parquet(RAW_HUBVERSE_TS)
    print(f"[fetch] {HUBVERSE_TS_URL}")
    r = requests.get(HUBVERSE_TS_URL, timeout=180)
    r.raise_for_status()
    df = pd.read_parquet(io.BytesIO(r.content))
    RAW_HUBVERSE_TS.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_HUBVERSE_TS, index=False)
    return df


def _build_snapshots_bundle(
    us_panel: pd.DataFrame,
    season: str,
    *,
    source: str = "auto",
    force: bool = False,
) -> tuple[pd.DataFrame, list[pd.Timestamp], str]:
    """Build (or load cached) 1-season unrevised weekly `as_of` snapshots table."""
    bundle_path = PROCESSED_DIR / f"backfill_snapshots_{season.replace('-', '_')}.parquet"
    ens = pd.read_parquet(PROCESSED_DIR / "flusight_ensemble_reference.parquet")
    all_origs = get_rolling_origins(us_panel, split="retrospective", flusight_ensemble_df=ens)
    season_origs = sorted(pd.to_datetime(all_origs.loc[(all_origs["season"] == season) & all_origs["is_flusight_origin"], "origin_date"]).tolist())
    if not season_origs:
        raise ValueError(f"No FluSight-aligned retrospective origins found for season {season!r}")

    if bundle_path.exists() and not force:
        snap = pd.read_parquet(bundle_path)
        src_used = str(snap["snapshot_source"].iloc[0])
        return snap, season_origs, src_used

    load_dotenv(Path(_REPO_ROOT) / ".env")
    has_delphi = bool(os.environ.get("DELPHI_EPIDATA_KEY", "").strip())
    use_epidatpy = (source == "epidatpy") or (source == "auto" and has_delphi)

    if use_epidatpy and not has_delphi:
        raise RuntimeError("--source epidatpy requires DELPHI_EPIDATA_KEY in .env")

    if use_epidatpy:
        print("[SOURCE] Using CMU Delphi epidatpy with DELPHI_EPIDATA_KEY ...")
        try:
            from epidatpy import EpiDataContext, EpiRange

            ctx = EpiDataContext(api_key=os.environ["DELPHI_EPIDATA_KEY"])
            rows = []
            for orig in season_origs:
                as_of_str = (orig + pd.Timedelta(days=4)).strftime("%Y%m%d")
                res = ctx.epidata_snapshot(
                    source="nhsn",
                    signals="confirmed_admissions_flu_ew",
                    geo_type="state",
                    snapshot_date=as_of_str,
                    reference_time=EpiRange("20220205", orig.strftime("%Y%m%d")),
                ).df()
                if not res.empty:
                    res["origin_date"] = orig
                    res["as_of"] = orig + pd.Timedelta(days=4)
                    res["region"] = res["geo_value"].str.upper()
                    res["week_end"] = pd.to_datetime(res["reference_time"])
                    res["target"] = "wk inc flu hosp"
                    res["observation"] = pd.to_numeric(res["value"], errors="coerce")
                    rows.append(res[["origin_date", "as_of", "region", "week_end", "target", "observation"]])
            if not rows:
                raise RuntimeError("epidatpy returned empty NHSN snapshot bundle")
            snap = pd.concat(rows, ignore_index=True)
            snap["snapshot_source"] = "delphi_epidatpy_v5"
            snap.to_parquet(bundle_path, index=False)
            return snap, season_origs, "delphi_epidatpy_v5"
        except Exception as exc:  # noqa: BLE001
            if source == "epidatpy":
                raise
            print(f"  [WARNING] epidatpy snapshot failed ({exc}); falling back to CDC FluSight Hubverse time-series.parquet.")

    print("[SOURCE] Using official CDC FluSight Hubverse versioned target-data/time-series.parquet (108 as_of vintages).")
    if not has_delphi:
        print("  (Note: DELPHI_EPIDATA_KEY not set in .env; Hubverse provides exact weekly CDC as_of vintages with zero API key.)")
    hv = _fetch_hubverse_vintages(force=force)
    fips_map = _load_flusight_fips_map()
    hv["as_of"] = pd.to_datetime(hv["as_of"])
    hv["week_end"] = pd.to_datetime(hv["target_end_date"])
    hv["region"] = hv["location"].astype(str).str.zfill(2).map(fips_map)
    hv = hv.loc[hv["region"].isin(set(us_panel["region"].unique())) & hv["target"].isin(["wk inc flu hosp", "wk inc flu prop ed visits"])].copy()
    avail_asofs = sorted(hv["as_of"].dropna().unique())

    parts = []
    for orig in season_origs:
        # Pick the vintage available right after origin_date (strictly <= origin_date + 5d;
        # FluSight publishes Wednesday +4d for the preceding Saturday origin_date).
        cands = [a for a in avail_asofs if a <= orig + pd.Timedelta(days=5)]
        if not cands:
            continue
        chosen_asof = cands[-1]
        sub = hv.loc[(hv["as_of"] == chosen_asof) & (hv["week_end"] <= orig), ["as_of", "region", "week_end", "target", "observation"]].copy()
        sub["origin_date"] = orig
        parts.append(sub)

    snap = pd.concat(parts, ignore_index=True)
    snap["observation"] = pd.to_numeric(snap["observation"], errors="coerce")
    snap["snapshot_source"] = "cdc_flusight_hubverse_as_of"
    snap.to_parquet(bundle_path, index=False)
    print(f"  Saved snapshot bundle: {bundle_path} ({len(snap):,} rows, {snap['origin_date'].nunique()} origins)")
    return snap, season_origs, "cdc_flusight_hubverse_as_of"


def build_as_of_panel_for_origin(
    finalized_panel: pd.DataFrame,
    snapshots_df: pd.DataFrame,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Replace admissions & ed_pct strictly <= origin_date with unrevised as_of snapshot values.

    NEVER inspects or returns rows where `week_end > origin_date`.
    """
    orig = pd.Timestamp(origin_date)
    hist = finalized_panel.loc[pd.to_datetime(finalized_panel["week_end"]) <= orig].copy()
    hist["week_end"] = pd.to_datetime(hist["week_end"])

    s_orig = snapshots_df.loc[(pd.to_datetime(snapshots_df["origin_date"]) == orig) & (pd.to_datetime(snapshots_df["week_end"]) <= orig)].copy()
    if s_orig.empty:
        return hist

    adm_snap = (
        s_orig.loc[s_orig["target"] == "wk inc flu hosp", ["region", "week_end", "observation"]]
        .drop_duplicates(["region", "week_end"], keep="last")
        .rename(columns={"observation": "_adm_asof"})
    )
    ed_snap = (
        s_orig.loc[s_orig["target"] == "wk inc flu prop ed visits", ["region", "week_end", "observation"]]
        .drop_duplicates(["region", "week_end"], keep="last")
        .rename(columns={"observation": "_ed_asof"})
    )

    hist = hist.merge(adm_snap, on=["region", "week_end"], how="left").merge(ed_snap, on=["region", "week_end"], how="left")
    if not adm_snap.empty:
        hist["admissions"] = np.where(hist["_adm_asof"].notna(), hist["_adm_asof"], hist["admissions"])
        hist["is_missing"] = hist["admissions"].isna().astype("int8")
    if not ed_snap.empty:
        # Hubverse ed visits are proportions (0..1); convert to percent if finalized panel uses percent (0..100)
        ed_fin_med = float(pd.to_numeric(hist["ed_pct"], errors="coerce").dropna().median())
        ed_snap_med = float(pd.to_numeric(hist["_ed_asof"], errors="coerce").dropna().median())
        scale = 100.0 if (ed_fin_med > 0.5 and ed_snap_med < 0.2) else 1.0
        hist["ed_pct"] = np.where(hist["_ed_asof"].notna(), hist["_ed_asof"] * scale, hist["ed_pct"])
        hist["ed_is_missing"] = hist["ed_pct"].isna().astype("int8")
    return hist.drop(columns=["_adm_asof", "_ed_asof"])


def _quantify_revision_magnitude(us_panel: pd.DataFrame, snap: pd.DataFrame, origins: list[pd.Timestamp]) -> None:
    fin = us_panel[["region", "week_end", "admissions"]].copy()
    fin["week_end"] = pd.to_datetime(fin["week_end"])
    s_adm = snap.loc[snap["target"] == "wk inc flu hosp"].copy()
    s_adm["origin_date"] = pd.to_datetime(s_adm["origin_date"])
    s_adm["week_end"] = pd.to_datetime(s_adm["week_end"])
    s_adm["lag_w"] = ((s_adm["origin_date"] - s_adm["week_end"]).dt.days // 7).astype(int)
    m = s_adm.loc[s_adm["lag_w"].isin([0, 1, 2])].merge(fin, on=["region", "week_end"], how="inner")
    m = m.dropna(subset=["observation", "admissions"])
    m["abs_diff"] = (m["observation"] - m["admissions"]).abs()
    m["rel_diff_pct"] = 100.0 * (m["observation"] - m["admissions"]) / np.maximum(m["admissions"], 1.0)
    print("\n=== BACKFILL REVISION MAGNITUDE (REAL-TIME as_of vs FINALIZED NHSN ADMISSIONS) ===")
    tbl = m.groupby("lag_w").agg(
        n=("abs_diff", "count"),
        mean_abs_diff=("abs_diff", "mean"),
        median_rel_pct=("rel_diff_pct", "median"),
        p95_abs_diff=("abs_diff", lambda s: float(np.quantile(s, 0.95))),
        pct_revised_gt5=("rel_diff_pct", lambda s: float(100.0 * (s.abs() > 5.0).mean())),
    )
    print(tbl.round(2).to_string())


def _run_lgbm_backfill(
    us_panel: pd.DataFrame,
    snap: pd.DataFrame,
    origins: list[pd.Timestamp],
    covariate_set: str,
) -> pd.DataFrame:
    import lightgbm as lgb

    hol_lookup = _load_holiday_lookup()
    all_preds = []
    for orig in origins:
        rt_panel = build_as_of_panel_for_origin(us_panel, snap, orig)
        slc = slice_origin_window(rt_panel, orig, tier="US", horizons=ALL_HORIZONS, holiday_lookup=hol_lookup)
        X_tr, y_tr, X_pr, meta, _ = build_lgbm_origin_features(slc, target_col="admissions", covariate_set=covariate_set, horizons=ALL_HORIZONS)
        q_mat = np.zeros((len(X_pr), len(DECILE_LEVELS)), dtype=np.float64)
        for j, tau in enumerate(DECILE_LEVELS):
            params = dict(LGBM_PARAMS, alpha=tau, n_jobs=-1)
            m = lgb.LGBMRegressor(**params)
            m.fit(X_tr, y_tr, categorical_feature=["region_cat"])
            q_mat[:, j] = m.predict(X_pr)
        q_out = log_rate_to_count(q_mat, meta["pop"].to_numpy(dtype=float)[:, None])
        rec = meta[["region", "origin_date", "horizon"]].copy().reset_index(drop=True)
        for j, col in enumerate(DECILE_COLS):
            rec[col] = q_out[:, j]
        all_preds.append(rec)

    preds = pd.concat(all_preds, ignore_index=True)
    # Score strictly against FINALIZED ground truth from us_panel!
    fin_targets = us_panel[["region", "week_end", "admissions"]].rename(columns={"week_end": "target_week_end", "admissions": "y_true"})
    preds["target_week_end"] = preds["origin_date"] + pd.to_timedelta(7 * preds["horizon"], unit="D")
    merged = preds.merge(fin_targets, on=["region", "target_week_end"], how="left")
    return finalize_predictions_df(merged, model="lgbm_quantile", tier="tier1_us", covariate_set=covariate_set)


def _run_tsfm_backfill(
    model_key: str,
    us_panel: pd.DataFrame,
    snap: pd.DataFrame,
    origins: list[pd.Timestamp],
    covariate_set: str,
    batch_size: int = 16,
) -> pd.DataFrame:
    import gc
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hol_lookup = _load_holiday_lookup()
    pred_rows = []
    model_name = "timesfm_3p0" if model_key == "timesfm3" else "chronos_2"

    if model_key == "timesfm3":
        import timesfm

        model = timesfm.TimesFM3Forecaster.from_pretrained(
            "google/timesfm-3.0-pytorch",
            device=device,
            per_core_batch_size=batch_size,
            token=os.environ.get("HF_TOKEN") or None,
        )
        try:
            for orig in origins:
                rt_panel = build_as_of_panel_for_origin(us_panel, snap, orig)
                slc = slice_origin_window(rt_panel, orig, tier="US", horizons=ALL_HORIZONS, holiday_lookup=hol_lookup)
                regs, ctxs, po, pf = build_timesfm3_inputs(slc, target_col="admissions", covariate_set=covariate_set)
                outs = list(model.predict_batch(contexts=ctxs, horizon=8, past_only_covariates=po, past_future_covariates=pf, ts_ids=regs, return_quantiles=True, make_positive=True, sort_quantiles=True, padding_mode="none"))
                for r, out in zip(regs, outs):
                    qd = postprocess_tsfm_quantiles(np.asarray(out.quantiles, dtype=np.float64))
                    for h in ALL_HORIZONS:
                        pred_rows.append({"region": r, "origin_date": orig, "horizon": h, **{c: float(qd[h - 1, j]) for j, c in enumerate(DECILE_COLS)}})
        finally:
            del model; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    else:
        from chronos import Chronos2Pipeline

        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=device)
        try:
            for orig in origins:
                rt_panel = build_as_of_panel_for_origin(us_panel, snap, orig)
                slc = slice_origin_window(rt_panel, orig, tier="US", horizons=ALL_HORIZONS, holiday_lookup=hol_lookup)
                regs, ctx_df, fut_df = build_chronos2_inputs(slc, target_col="admissions", covariate_set=covariate_set)
                pdf = pipe.predict_df(ctx_df, future_df=fut_df, prediction_length=8, quantile_levels=list(DECILE_LEVELS), id_column="region", timestamp_column="week_end", target="target", batch_size=batch_size)
                qcols = [f"{t:.1f}" if f"{t:.1f}" in pdf.columns else t for t in DECILE_LEVELS]
                qm = postprocess_tsfm_quantiles(pdf[qcols].to_numpy(dtype=np.float64))
                pw = pdf[["region", "week_end"]].copy()
                pw["week_end"] = pd.to_datetime(pw["week_end"])
                pw["horizon"] = ((pw["week_end"] - orig).dt.days // 7).astype(int)
                for j, c in enumerate(DECILE_COLS): pw[c] = qm[:, j]
                pw["origin_date"] = orig
                pred_rows.extend(pw.loc[pw["horizon"].isin(ALL_HORIZONS), ["region", "origin_date", "horizon", *DECILE_COLS]].to_dict("records"))
        finally:
            del pipe; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    preds = pd.DataFrame(pred_rows)
    fin_targets = us_panel[["region", "week_end", "admissions"]].rename(columns={"week_end": "target_week_end", "admissions": "y_true"})
    preds["target_week_end"] = preds["origin_date"] + pd.to_timedelta(7 * preds["horizon"], unit="D")
    merged = preds.merge(fin_targets, on=["region", "target_week_end"], how="left")
    return finalize_predictions_df(merged, model=model_name, tier="tier1_us", covariate_set=covariate_set)


def _compute_penalty_table(season: str) -> pd.DataFrame:
    rows = []
    for p in sorted(BACKFILL_DIR.glob(f"backfill_{season.replace('-', '_')}_*.parquet")):
        rt = pd.read_parquet(p)
        validate_predictions_df(rt)
        model_name = str(rt["model"].iloc[0])
        cov_set = str(rt["covariate_set"].iloc[0])
        fin_path = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier="tier1_us", target_col="admissions", model=model_name, covariate_set=cov_set)
        if not fin_path.exists():
            continue
        fin = pd.read_parquet(fin_path)
        m = rt.merge(fin, on=["region", "origin_date", "horizon"], suffixes=("_rt", "_fin"))
        m = m.loc[m["region"] != "US"].copy()
        m["wis_rt"] = decile_wis(m["y_true_fin"].to_numpy(), m[[f"{c}_rt" for c in DECILE_COLS]].to_numpy())
        m["wis_fin"] = decile_wis(m["y_true_fin"].to_numpy(), m[[f"{c}_fin" for c in DECILE_COLS]].to_numpy())
        m["cov80_rt"] = ((m["y_true_fin"] >= m["q0.1_rt"]) & (m["y_true_fin"] <= m["q0.9_rt"])).astype(float)
        m["cov80_fin"] = ((m["y_true_fin"] >= m["q0.1_fin"]) & (m["y_true_fin"] <= m["q0.9_fin"])).astype(float)
        for hg, hset in (("h1_4", PRIMARY_HORIZONS), ("h5_8", (5, 6, 7, 8))):
            sub = m.loc[m["horizon"].isin(hset) & m["y_true_fin"].notna()]
            if sub.empty:
                continue
            w_rt = float(sub["wis_rt"].mean())
            w_fin = float(sub["wis_fin"].mean())
            rows.append({
                "season": season,
                "model": model_name,
                "covariate_set": cov_set,
                "horizon_group": hg,
                "n": int(len(sub)),
                "wis_finalized": round(w_fin, 2),
                "wis_real_time": round(w_rt, 2),
                "backfill_penalty_wis": round(w_rt - w_fin, 2),
                "penalty_pct": round(100.0 * (w_rt - w_fin) / max(w_fin, 1e-6), 2),
                "cov80_finalized": round(float(sub["cov80_fin"].mean()), 3),
                "cov80_real_time": round(float(sub["cov80_rt"].mean()), 3),
            })
    df_pen = pd.DataFrame(rows)
    if not df_pen.empty:
        out_csv = RESULTS_DIR / "backfill_penalty_summary.csv"
        df_pen.to_csv(out_csv, index=False)
        print("\n=== REAL-TIME BACKFILL PENALTY (WIS_real_time - WIS_finalized, US 50 states+DC) ===")
        print(df_pen.to_string(index=False))
        print(f"Saved: {out_csv}")
    return df_pen


def main() -> None:
    parser = argparse.ArgumentParser(description="1-season real-time as_of backfill stress test.")
    parser.add_argument("--season", default="2025-2026", choices=["2024-2025", "2025-2026"])
    parser.add_argument("--source", default="auto", choices=["auto", "epidatpy", "hubverse"])
    parser.add_argument("--models", default="lgbm", help="Comma-separated: lgbm,timesfm3,chronos2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--summarize-only", action="store_true", help="Recompute penalty summary across existing Parquet files in results/backfill/.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    BACKFILL_DIR.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        _compute_penalty_table(args.season)
        return

    us_panel = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    snap, origins, src_used = _build_snapshots_bundle(us_panel, args.season, source=args.source, force=args.force)
    print(f"Season {args.season}: {len(origins)} origins ({origins[0].date()} .. {origins[-1].date()}) | source={src_used}")
    _quantify_revision_magnitude(us_panel, snap, origins)

    model_keys = {m.strip() for m in args.models.split(",") if m.strip()}
    s_tag = args.season.replace("-", "_")

    for key in ("lgbm", "timesfm3", "chronos2"):
        if key not in model_keys:
            continue
        cov_list = ("env_holiday_ed", "univariate") if key == "lgbm" else ("env_holiday_ed",)
        for cov in cov_list:
            out_p = BACKFILL_DIR / f"backfill_{s_tag}_{key}__{cov}.parquet"
            if out_p.exists() and not args.force:
                print(f"[SKIP cached] {out_p.name}")
                continue
            t0 = time.perf_counter()
            if key == "lgbm":
                df = _run_lgbm_backfill(us_panel, snap, origins, cov)
            else:
                df = _run_tsfm_backfill(key, us_panel, snap, origins, cov, batch_size=args.batch_size)
            df.to_parquet(out_p, index=False)
            print(f"[DONE {time.perf_counter() - t0:.2f}s | {len(df):,} rows] {out_p.name}")

    _compute_penalty_table(args.season)


if __name__ == "__main__":
    main()
