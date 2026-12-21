"""Adaptive Conformal Inference (ACI) wrapper for strictly causal online calibration.

Implements Gibbs & Candès (2021) Adaptive Conformal Inference in variance-stabilized
`log(y + 1)` space (identity on `[0, 1]` for rate targets) over conformalized
quantile regression (CQR) nonconformity scores:
    E_s = max(z_q10_s - z_y_s, z_y_s - z_q90_s)

Strict horizon-aware causal barrier:
    A prediction issued at origin `s` for horizon `h` (target_week_end = s + 7*h)
    is NEVER used to update `alpha_t` or the score buffer until `origin_date >= s + 7*h`.

Generates calibrated **80%** and **95%** intervals and reports before vs. after coverage
and average width overall, across the 4 epidemic phases, and across Q1..Q4 population quartiles.
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd

from src.eval.metrics import average_interval_width, empirical_coverage, validate_predictions_df
from src.eval.phases import label_epidemic_phases
from src.eval.splits import PRIMARY_HORIZONS, SECONDARY_HORIZONS, get_rolling_origins
from src.models.common import DEFAULT_PREDICTIONS_DIR, PROCESSED_DIR, RESULTS_DIR

ACI_DIR = RESULTS_DIR / "aci"
CONFIGS_DIR = Path(_REPO_ROOT) / "configs"

# Normal z ratio for naive uncalibrated 95% interval reference derived from [q0.1, q0.9]
_Z95_OVER_Z80 = 1.959963984540054 / 1.2815515655446004


def _to_z(x: np.ndarray | float, is_rate_target: bool) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if is_rate_target:
        return np.clip(arr, 0.0, 1.0)
    return np.log1p(np.maximum(arr, 0.0))


def _from_z(z: np.ndarray | float, is_rate_target: bool) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    if is_rate_target:
        return np.clip(arr, 0.0, 1.0)
    return np.expm1(np.maximum(arr, 0.0))


def run_aci_calibration(
    preds_df: pd.DataFrame,
    *,
    gamma: float = 0.05,
    window: int = 52,
    min_calib: int = 5,
    group_by: str = "region",
    is_rate_target: bool = False,
) -> pd.DataFrame:
    """Apply strictly causal online ACI calibration generating 80% and 95% intervals."""
    if group_by not in ("region", "pop_quartile"):
        raise ValueError(f"group_by must be 'region' or 'pop_quartile', got {group_by!r}")
    if group_by not in preds_df.columns:
        raise ValueError(f"preds_df missing group_by column {group_by!r}")
    validate_predictions_df(preds_df)

    df = preds_df.copy()
    df["origin_date"] = pd.to_datetime(df["origin_date"])
    df["target_week_end"] = df["origin_date"] + pd.to_timedelta(7 * df["horizon"].astype(int), unit="D")
    df = df.sort_values([group_by, "horizon", "origin_date", "region"]).reset_index(drop=True)

    n = len(df)
    raw_lo80 = df["q0.1"].to_numpy(dtype=np.float64)
    raw_med = df["q0.5"].to_numpy(dtype=np.float64)
    raw_hi80 = df["q0.9"].to_numpy(dtype=np.float64)
    y_true = pd.to_numeric(df["y_true"], errors="coerce").to_numpy(dtype=np.float64)

    z_lo80_raw = _to_z(raw_lo80, is_rate_target)
    z_med = _to_z(raw_med, is_rate_target)
    z_hi80_raw = _to_z(raw_hi80, is_rate_target)
    z_y = np.where(np.isfinite(y_true), _to_z(np.where(np.isfinite(y_true), y_true, 0.0), is_rate_target), np.nan)

    # Naive uncalibrated 95% reference scaled in variance-stabilized z-space
    z_lo95_raw = z_med - _Z95_OVER_Z80 * (z_med - z_lo80_raw)
    z_hi95_raw = z_med + _Z95_OVER_Z80 * (z_hi80_raw - z_med)
    if is_rate_target:
        z_lo95_raw = np.clip(z_lo95_raw, 0.0, 1.0)
        z_hi95_raw = np.clip(z_hi95_raw, 0.0, 1.0)
    else:
        z_lo95_raw = np.maximum(z_lo95_raw, 0.0)

    out_lo80 = np.zeros(n, dtype=np.float64)
    out_hi80 = np.zeros(n, dtype=np.float64)
    out_lo95 = np.zeros(n, dtype=np.float64)
    out_hi95 = np.zeros(n, dtype=np.float64)
    out_a80 = np.zeros(n, dtype=np.float64)
    out_a95 = np.zeros(n, dtype=np.float64)
    out_q80 = np.zeros(n, dtype=np.float64)
    out_q95 = np.zeros(n, dtype=np.float64)

    orig_ns = df["origin_date"].to_numpy()
    target_ns = df["target_week_end"].to_numpy()

    for (_grp, _h), idx_arr in df.groupby([group_by, "horizon"], sort=False).groups.items():
        pos = np.asarray(idx_arr)
        # Primary mode is group_by="region" (eff_gamma == gamma).
        # For group_by="pop_quartile", rescale learning rate by 1 / n_regions_in_group so
        # each weekly origin shifts alpha_t by ~gamma rather than ~13 * gamma.
        n_regions_in_grp = int(df.loc[pos, "region"].nunique())
        eff_gamma = (gamma / max(n_regions_in_grp, 1)) if group_by == "pop_quartile" else gamma

        alpha_80 = 0.20
        alpha_95 = 0.05
        scores: deque[float] = deque(maxlen=window)
        pending: list[tuple[np.datetime64, float, float, float, float, float, float, float]] = []

        # Group indices by origin_date (already sorted)
        sub_origs = orig_ns[pos]
        uniq_origs = pd.unique(sub_origs)
        for cur_o in uniq_origs:
            # 1. Flush ONLY strictly realized past predictions (target_week_end <= cur_o)
            still_pending = []
            for item in pending:
                t_end, zy_i, zl10, zh90, zl80_iss, zh80_iss, zl95_iss, zh95_iss = item
                if t_end <= cur_o:
                    if np.isfinite(zy_i):
                        e_s = max(zl10 - zy_i, zy_i - zh90)
                        scores.append(float(e_s))
                        err_80 = 0.0 if (zl80_iss <= zy_i <= zh80_iss) else 1.0
                        err_95 = 0.0 if (zl95_iss <= zy_i <= zh95_iss) else 1.0
                        alpha_80 = float(np.clip(alpha_80 + eff_gamma * (0.20 - err_80), 0.001, 0.999))
                        alpha_95 = float(np.clip(alpha_95 + eff_gamma * (0.05 - err_95), 0.001, 0.999))
                else:
                    still_pending.append(item)
            pending = still_pending

            # 2. Compute conformal quantile corrections from buffer strictly < cur_o
            if len(scores) >= min_calib:
                buf = np.asarray(scores, dtype=np.float64)
                q_80 = float(np.quantile(buf, np.clip(1.0 - alpha_80, 0.0, 1.0), method="higher"))
                q_95 = float(np.quantile(buf, np.clip(1.0 - alpha_95, 0.0, 1.0), method="higher"))
                q_95 = max(q_95, q_80)
                use_conformal = True
            else:
                q_80 = 0.0
                q_95 = 0.0
                use_conformal = False

            # 3. Issue calibrated intervals for all rows at cur_o
            cur_rows = pos[sub_origs == cur_o]
            for r_idx in cur_rows:
                zl10 = float(z_lo80_raw[r_idx])
                zm = float(z_med[r_idx])
                zh90 = float(z_hi80_raw[r_idx])

                if use_conformal:
                    zl80 = zl10 - q_80
                    zh80 = zh90 + q_80
                    zl95 = zl10 - q_95
                    zh95 = zh90 + q_95
                else:
                    zl80 = zl10
                    zh80 = zh90
                    zl95 = float(z_lo95_raw[r_idx])
                    zh95 = float(z_hi95_raw[r_idx])

                # Enforce strict nesting in z-space: zl95 <= zl80 <= zm <= zh80 <= zh95
                zl80 = min(zl80, zm)
                zh80 = max(zh80, zm)
                zl95 = min(zl95, zl80)
                zh95 = max(zh95, zh80)

                if is_rate_target:
                    zl95, zl80, zh80, zh95 = [float(np.clip(v, 0.0, 1.0)) for v in (zl95, zl80, zh80, zh95)]
                else:
                    zl95, zl80, zh80, zh95 = [float(max(v, 0.0)) for v in (zl95, zl80, zh80, zh95)]

                out_lo80[r_idx] = _from_z(zl80, is_rate_target)
                out_hi80[r_idx] = _from_z(zh80, is_rate_target)
                out_lo95[r_idx] = _from_z(zl95, is_rate_target)
                out_hi95[r_idx] = _from_z(zh95, is_rate_target)
                out_a80[r_idx] = alpha_80
                out_a95[r_idx] = alpha_95
                out_q80[r_idx] = q_80
                out_q95[r_idx] = q_95

                pending.append((target_ns[r_idx], float(z_y[r_idx]), zl10, zh90, zl80, zh80, zl95, zh95))

    df["lower_80_raw"] = raw_lo80
    df["upper_80_raw"] = raw_hi80
    df["lower_95_raw_scaled"] = _from_z(z_lo95_raw, is_rate_target)
    df["upper_95_raw_scaled"] = _from_z(z_hi95_raw, is_rate_target)
    df["lower_80_aci"] = out_lo80
    df["upper_80_aci"] = out_hi80
    df["lower_95_aci"] = out_lo95
    df["upper_95_aci"] = out_hi95
    df["alpha_t_80"] = out_a80
    df["alpha_t_95"] = out_a95
    df["conformal_q80"] = out_q80
    df["conformal_q95"] = out_q95
    return df


def _summarize_slice(sub: pd.DataFrame) -> dict[str, Any]:
    yt = sub["y_true"].to_numpy(dtype=np.float64)
    n = int(np.isfinite(yt).sum())
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "raw_cov80": empirical_coverage(yt, sub["lower_80_raw"], sub["upper_80_raw"]),
        "aci_cov80": empirical_coverage(yt, sub["lower_80_aci"], sub["upper_80_aci"]),
        "raw_w80": average_interval_width(sub["lower_80_raw"], sub["upper_80_raw"]),
        "aci_w80": average_interval_width(sub["lower_80_aci"], sub["upper_80_aci"]),
        "raw_cov95": empirical_coverage(yt, sub["lower_95_raw_scaled"], sub["upper_95_raw_scaled"]),
        "aci_cov95": empirical_coverage(yt, sub["lower_95_aci"], sub["upper_95_aci"]),
        "raw_w95": average_interval_width(sub["lower_95_raw_scaled"], sub["upper_95_raw_scaled"]),
        "aci_w95": average_interval_width(sub["lower_95_aci"], sub["upper_95_aci"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 ACI calibration across key models.")
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--window", type=int, default=52)
    args = parser.parse_args()

    ACI_DIR.mkdir(parents=True, exist_ok=True)
    us_panel = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    who_panel = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")
    us_meta = pd.read_csv(CONFIGS_DIR / "us_state_metadata.csv")
    q_map = dict(zip(us_meta["region"], us_meta["pop_quartile"]))

    us_orig = get_rolling_origins(us_panel, split="all")
    who_orig = get_rolling_origins(who_panel, split="all")
    us_split_map = dict(zip(pd.to_datetime(us_orig["origin_date"]), us_orig["split"]))
    who_split_map = dict(zip(pd.to_datetime(who_orig["origin_date"]), who_orig["split"]))

    # Evaluation-only phase labels indexed by (region, target_week_end)
    us_phases = label_epidemic_phases(us_panel, "admissions")[["region", "week_end", "epi_phase"]].rename(
        columns={"week_end": "target_week_end"}
    )
    who_sari_phases = label_epidemic_phases(who_panel, "sari")[["region", "week_end", "epi_phase"]].rename(
        columns={"week_end": "target_week_end"}
    )
    who_pos_phases = label_epidemic_phases(who_panel, "positivity_rate")[["region", "week_end", "epi_phase"]].rename(
        columns={"week_end": "target_week_end"}
    )

    targets = [
        # US Tier 1 (both per-region and per-quartile ACI)
        ("tier1_us_admissions__lgbm_quantile__env_holiday_ed.parquet", "tier1_us", False, us_phases, ("region", "pop_quartile")),
        ("tier1_us_admissions__timesfm_3p0__env_holiday_ed.parquet", "tier1_us", False, us_phases, ("region", "pop_quartile")),
        ("tier1_us_admissions__timesfm_3p0__univariate.parquet", "tier1_us", False, us_phases, ("region", "pop_quartile")),
        ("tier1_us_admissions__chronos_2__env_holiday_ed.parquet", "tier1_us", False, us_phases, ("region", "pop_quartile")),
        ("tier1_us_admissions__chronos_2__univariate.parquet", "tier1_us", False, us_phases, ("region", "pop_quartile")),
        # WHO Tier 2 (per-region ACI)
        ("tier2_who_sari__lgbm_quantile__env_holiday.parquet", "tier2_who_sari", False, who_sari_phases, ("region",)),
        ("tier2_who_sari__timesfm_3p0__env_holiday.parquet", "tier2_who_sari", False, who_sari_phases, ("region",)),
        ("tier2_who_sari__chronos_2__univariate.parquet", "tier2_who_sari", False, who_sari_phases, ("region",)),
        ("tier2_who_positivity_positivity_rate__lgbm_quantile__univariate.parquet", "tier2_who_positivity", True, who_pos_phases, ("region",)),
        ("tier2_who_positivity_positivity_rate__timesfm_3p0__univariate.parquet", "tier2_who_positivity", True, who_pos_phases, ("region",)),
        ("tier2_who_positivity_positivity_rate__chronos_2__univariate.parquet", "tier2_who_positivity", True, who_pos_phases, ("region",)),
    ]

    overall_rows, phase_rows, quart_rows = [], [], []

    for fname, tier, is_rate, phase_df, group_modes in targets:
        fpath = DEFAULT_PREDICTIONS_DIR / fname
        if not fpath.exists():
            print(f"[SKIP missing] {fname}")
            continue
        raw = pd.read_parquet(fpath)
        if tier == "tier1_us":
            raw = raw.loc[raw["region"] != "US"].copy()
            raw["pop_quartile"] = raw["region"].map(q_map)
        split_map = us_split_map if tier == "tier1_us" else who_split_map
        model_name = str(raw["model"].iloc[0])
        cov_set = str(raw["covariate_set"].iloc[0])

        for gmode in group_modes:
            cal = run_aci_calibration(
                raw,
                gamma=args.gamma,
                window=args.window,
                group_by=gmode,
                is_rate_target=is_rate,
            )
            cal["split"] = cal["origin_date"].map(split_map)
            cal = cal.merge(phase_df, on=["region", "target_week_end"], how="left")
            out_name = f"{fpath.stem}__aci_{gmode}.parquet"
            cal.to_parquet(ACI_DIR / out_name, index=False)

            # Overall by split & horizon group
            for split_val in ("retrospective", "prospective"):
                for hg, h_set in (("h1_4", PRIMARY_HORIZONS), ("h5_8", SECONDARY_HORIZONS)):
                    sub = cal.loc[(cal["split"] == split_val) & (cal["horizon"].isin(h_set))]
                    s = _summarize_slice(sub)
                    if s["n"] == 0:
                        continue
                    overall_rows.append({"tier": tier, "model": model_name, "covariate_set": cov_set, "aci_group": gmode, "split": split_val, "horizon_group": hg, **s})

            # By epidemic phase (retrospective h1_4)
            retro_h14 = cal.loc[(cal["split"] == "retrospective") & (cal["horizon"].isin(PRIMARY_HORIZONS))]
            for ph, ph_grp in retro_h14.groupby("epi_phase", sort=True):
                if ph == "missing":
                    continue
                s = _summarize_slice(ph_grp)
                if s["n"] == 0:
                    continue
                phase_rows.append({"tier": tier, "model": model_name, "covariate_set": cov_set, "aci_group": gmode, "epi_phase": ph, **s})

            # By population quartile (US retrospective h1_4)
            if tier == "tier1_us":
                for q_lbl in ("Q1", "Q2", "Q3", "Q4"):
                    q_grp = retro_h14.loc[retro_h14["pop_quartile"] == q_lbl]
                    s = _summarize_slice(q_grp)
                    if s["n"] == 0:
                        continue
                    quart_rows.append({"tier": tier, "model": model_name, "covariate_set": cov_set, "aci_group": gmode, "pop_quartile": q_lbl, **s})

    df_ov = pd.DataFrame(overall_rows)
    df_ph = pd.DataFrame(phase_rows)
    df_qt = pd.DataFrame(quart_rows)
    df_ov.to_csv(RESULTS_DIR / "aci_summary_overall.csv", index=False)
    df_ph.to_csv(RESULTS_DIR / "aci_summary_by_phase.csv", index=False)
    df_qt.to_csv(RESULTS_DIR / "aci_summary_by_quartile.csv", index=False)

    pd.set_option("display.max_columns", 20); pd.set_option("display.width", 200)
    print("\n=== ACI BEFORE vs AFTER — US TIER 1 (RETROSPECTIVE h=1..4, group_by=region) ===")
    m = (df_ov["tier"] == "tier1_us") & (df_ov["split"] == "retrospective") & (df_ov["horizon_group"] == "h1_4") & (df_ov["aci_group"] == "region")
    print(df_ov.loc[m, ["model", "covariate_set", "n", "raw_cov80", "aci_cov80", "raw_w80", "aci_w80", "raw_cov95", "aci_cov95", "raw_w95", "aci_w95"]].round(3).to_string(index=False))

    print("\n=== ACI ONSET & PEAK +/- 2W — US TIER 1 (group_by=region, RETRO h=1..4) ===")
    mp = (df_ph["tier"] == "tier1_us") & (df_ph["aci_group"] == "region") & (df_ph["epi_phase"].isin(["onset_acceleration", "peak_window"]))
    print(df_ph.loc[mp, ["model", "covariate_set", "epi_phase", "n", "raw_cov80", "aci_cov80", "raw_cov95", "aci_cov95", "aci_w80", "aci_w95"]].round(3).to_string(index=False))

    print("\n=== ACI Q1 (SMALL/RURAL) vs Q4 (LARGE/URBAN) — US TIER 1 (group_by=region [PRIMARY] vs pop_quartile [RESCALED], RETRO h=1..4) ===")
    mq = df_qt["pop_quartile"].isin(["Q1", "Q4"])
    print(df_qt.loc[mq, ["model", "covariate_set", "aci_group", "pop_quartile", "n", "raw_cov80", "aci_cov80", "raw_cov95", "aci_cov95", "aci_w80", "aci_w95"]].round(3).to_string(index=False))

    print("\n=== ACI TIER 2 WHO (ARMENIA + ALL WHO, RETRO h=1..4) ===")
    mw = (df_ov["tier"].str.startswith("tier2")) & (df_ov["split"] == "retrospective") & (df_ov["horizon_group"] == "h1_4")
    print(df_ov.loc[mw, ["tier", "model", "covariate_set", "n", "raw_cov80", "aci_cov80", "raw_cov95", "aci_cov95"]].round(3).to_string(index=False))
    print("\nSaved ACI CSVs to results/aci_summary_{overall,by_phase,by_quartile}.csv and calibrated Parquets to results/aci/")


if __name__ == "__main__":
    main()
