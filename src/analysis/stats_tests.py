"""Paired statistical significance tests with Benjamini–Hochberg FDR correction.

Computes on weekly origin-level paired WIS differences d_t = mean_WIS(A, t) - mean_WIS(B, t)
(negative d_t means Model A beats Model B):
  - Diebold–Mariano (DM) test with Newey–West HAC variance (Bartlett kernel,
    bandwidth = max(0, horizon_lag - 1)) and Harvey–Leybourne–Newbold finite-sample
    Student-t adjustment.
  - Two-sided Wilcoxon signed-rank test.
  - Circular block-bootstrap 95% confidence intervals (preserving temporal autocorrelation).
  - Step-up Benjamini–Hochberg FDR correction within each evaluation family.

Strictly separates Tier 1 (US 50 states+DC) vs Tier 2 (WHO SARI / ILI / Positivity +
Armenia ARM-only), Retrospective vs Prospective, Horizon (h1_4 vs h5_8), and Epidemic Phase.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
from scipy import stats

from src.eval.metrics import DECILE_COLS, decile_wis, score_predictions_df, validate_predictions_df
from src.eval.phases import PHASE_BASELINE, PHASE_DECLINE, PHASE_ONSET, PHASE_PEAK, label_epidemic_phases
from src.eval.splits import PRIMARY_HORIZONS, SECONDARY_HORIZONS, get_rolling_origins
from src.models.common import DEFAULT_PREDICTIONS_DIR, PROCESSED_DIR, RESULTS_DIR, checkpoint_path, compute_region_scales

TABLES_DIR = RESULTS_DIR / "tables"


def benjamini_hochberg_fdr(p_values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Exact step-up Benjamini–Hochberg FDR q-values, preserving NaN entries."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full(p.shape, np.nan, dtype=np.float64)
    valid_mask = np.isfinite(p)
    if not valid_mask.any():
        return q
    pv = np.clip(p[valid_mask], 0.0, 1.0)
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    # Enforce monotonicity backwards from largest p-value
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    q[valid_mask] = out
    return q


def diebold_mariano_test(d: np.ndarray | Sequence[float], *, horizon_lag: int = 1) -> tuple[float, float]:
    """Two-sided Diebold–Mariano test with Newey–West HAC variance & HLN small-sample correction."""
    arr = np.asarray(d, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_len = arr.size
    if t_len < 4:
        return float("nan"), float("nan")

    mean_d = float(np.mean(arr))
    dc = arr - mean_d
    if np.allclose(dc, 0.0, atol=1e-15):
        if abs(mean_d) < 1e-15:
            return 0.0, 1.0
        return float(np.sign(mean_d) * np.inf), 0.0

    # Sample autocovariances with Bartlett kernel up to max_lag = max(0, horizon_lag - 1)
    max_lag = min(max(0, int(horizon_lag) - 1), t_len - 2)
    gamma_0 = float(np.dot(dc, dc) / t_len)
    var_lr = gamma_0
    for k in range(1, max_lag + 1):
        w_k = 1.0 - (k / (max_lag + 1.0))
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / t_len)
        var_lr += 2.0 * w_k * gamma_k

    # Guard against rare negative finite-sample HAC estimate
    if not np.isfinite(var_lr) or var_lr <= 1e-15:
        var_lr = gamma_0
    if var_lr <= 1e-15:
        return float("nan"), float("nan")

    dm_raw = mean_d / np.sqrt(var_lr / t_len)
    # Harvey, Leybourne, & Newbold (1997) finite-sample adjustment
    h = max(1, int(horizon_lag))
    hln_sq = (t_len + 1.0 - 2.0 * h + (h * (h - 1.0)) / t_len) / t_len
    if hln_sq > 0.0:
        dm_stat = float(dm_raw * np.sqrt(hln_sq))
    else:
        dm_stat = float(dm_raw)

    p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=t_len - 1))
    return dm_stat, p_val


def wilcoxon_signed_rank(d: np.ndarray | Sequence[float]) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test on finite paired differences."""
    arr = np.asarray(d, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 6:
        return float("nan"), float("nan")
    if np.allclose(arr, 0.0, atol=1e-15):
        return 0.0, 1.0
    try:
        res = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def block_bootstrap_ci(
    d: np.ndarray | Sequence[float],
    *,
    block_len: int = 4,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Circular moving-block bootstrap 95% CI for mean of weekly series `d`."""
    arr = np.asarray(d, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_len = arr.size
    if t_len == 0:
        return float("nan"), float("nan")
    if t_len == 1 or np.allclose(arr, arr[0], atol=1e-15):
        val = float(arr[0])
        return val, val

    b_len = min(max(1, int(block_len)), t_len)
    n_blocks = int(np.ceil(t_len / b_len))
    rng = np.random.default_rng(seed)

    # Vectorized circular block resampling
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    offsets = np.arange(b_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t_len
    samples = arr[idx].reshape(n_boot, n_blocks * b_len)[:, :t_len]
    boot_means = samples.mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return lo, hi


def paired_wis_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    horizon_lag: int = 4,
    block_len: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired origin-level WIS difference stats (Model A - Model B; negative favors A)."""
    validate_predictions_df(df_a)
    validate_predictions_df(df_b)
    if df_a["tier"].iloc[0] != df_b["tier"].iloc[0]:
        raise ValueError("Refusing to compare models from different tiers!")

    m = df_a.merge(df_b, on=["region", "origin_date", "horizon"], suffixes=("_a", "_b"))
    m = m.loc[np.isfinite(m["y_true_a"])].copy()
    if m.empty:
        return {"n_obs": 0, "n_origins": 0, "wis_a": np.nan, "wis_b": np.nan, "mean_diff": np.nan, "rel_diff_pct": np.nan, "ci95_low": np.nan, "ci95_high": np.nan, "dm_stat": np.nan, "dm_p": np.nan, "wilcoxon_stat": np.nan, "wilcoxon_p": np.nan}

    qa = m[[f"{c}_a" for c in DECILE_COLS]].to_numpy(dtype=np.float64)
    qb = m[[f"{c}_b" for c in DECILE_COLS]].to_numpy(dtype=np.float64)
    yt = m["y_true_a"].to_numpy(dtype=np.float64)
    m["wis_a"] = decile_wis(yt, qa)
    m["wis_b"] = decile_wis(yt, qb)
    m["diff"] = m["wis_a"] - m["wis_b"]

    weekly = m.groupby("origin_date", sort=True)["diff"].mean().to_numpy(dtype=np.float64)
    wis_a = float(m["wis_a"].mean())
    wis_b = float(m["wis_b"].mean())
    mean_diff = float(np.mean(weekly))
    rel_pct = 100.0 * (wis_a - wis_b) / max(wis_b, 1e-12)
    ci_lo, ci_hi = block_bootstrap_ci(weekly, block_len=block_len, seed=seed)
    dm_stat, dm_p = diebold_mariano_test(weekly, horizon_lag=horizon_lag)
    w_stat, w_p = wilcoxon_signed_rank(weekly)
    return {
        "n_obs": int(len(m)),
        "n_origins": int(weekly.size),
        "wis_a": wis_a,
        "wis_b": wis_b,
        "mean_diff": mean_diff,
        "rel_diff_pct": rel_pct,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "dm_stat": dm_stat,
        "dm_p": dm_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
    }


def _apply_fdr_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["dm_q_fdr"] = np.nan
    out["wilcoxon_q_fdr"] = np.nan
    for _, idx in out.groupby(group_cols, sort=False).groups.items():
        pos = list(idx)
        out.loc[pos, "dm_q_fdr"] = benjamini_hochberg_fdr(out.loc[pos, "dm_p"].to_numpy())
        out.loc[pos, "wilcoxon_q_fdr"] = benjamini_hochberg_fdr(out.loc[pos, "wilcoxon_p"].to_numpy())
    out["dm_sig_05"] = out["dm_q_fdr"] < 0.05
    out["wilcoxon_sig_05"] = out["wilcoxon_q_fdr"] < 0.05
    return out


def _load_pred(
    tier: str,
    target_col: str,
    model: str,
    cov: str,
    max_hist: int | None = None,
) -> pd.DataFrame:
    p = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier=tier, target_col=target_col, model=model, covariate_set=cov, max_history_weeks=max_hist)
    df = pd.read_parquet(p)
    df["origin_date"] = pd.to_datetime(df["origin_date"])
    df["target_week_end"] = df["origin_date"] + pd.to_timedelta(7 * df["horizon"].astype(int), unit="D")
    return df


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    us_panel = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    who_panel = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")
    ens_ref = pd.read_parquet(PROCESSED_DIR / "flusight_ensemble_reference.parquet")

    us_orig = get_rolling_origins(us_panel, split="all", flusight_ensemble_df=ens_ref)
    who_orig = get_rolling_origins(who_panel, split="all")
    us_split_map = dict(zip(pd.to_datetime(us_orig["origin_date"]), us_orig["split"]))
    who_split_map = dict(zip(pd.to_datetime(who_orig["origin_date"]), who_orig["split"]))
    us_fs_set = set(pd.to_datetime(us_orig.loc[us_orig["is_flusight_origin"], "origin_date"]))

    # --- 1. TIER 1 US OVERALL COMPARISONS (50 states + DC) ---
    us_models: dict[str, pd.DataFrame] = {
        "timesfm3_ed": _load_pred("tier1_us", "admissions", "timesfm_3p0", "env_holiday_ed"),
        "timesfm3_env": _load_pred("tier1_us", "admissions", "timesfm_3p0", "env_holiday"),
        "timesfm3_uni": _load_pred("tier1_us", "admissions", "timesfm_3p0", "univariate"),
        "timesfm25_uni": _load_pred("tier1_us", "admissions", "timesfm_2p5", "univariate"),
        "chronos2_uni": _load_pred("tier1_us", "admissions", "chronos_2", "univariate"),
        "chronos2_ed": _load_pred("tier1_us", "admissions", "chronos_2", "env_holiday_ed"),
        "arimax_uni": _load_pred("tier1_us", "admissions", "harmonic_arimax", "univariate"),
        "arimax_ed": _load_pred("tier1_us", "admissions", "harmonic_arimax", "env_holiday_ed"),
        "lgbm_ed": _load_pred("tier1_us", "admissions", "lgbm_quantile", "env_holiday_ed"),
        "lgbm_uni": _load_pred("tier1_us", "admissions", "lgbm_quantile", "univariate"),
        "lgbm_ed_26w": _load_pred("tier1_us", "admissions", "lgbm_quantile", "env_holiday_ed", 26),
        "lgbm_ed_52w": _load_pred("tier1_us", "admissions", "lgbm_quantile", "env_holiday_ed", 52),
        "lgbm_ed_104w": _load_pred("tier1_us", "admissions", "lgbm_quantile", "env_holiday_ed", 104),
        "flusight_ens": _load_pred("tier1_us", "admissions", "flusight_ensemble", "reference"),
        "autoets_uni": _load_pred("tier1_us", "admissions", "autoets", "univariate"),
        "snaive_52w": _load_pred("tier1_us", "admissions", "seasonal_naive_52w", "univariate"),
    }
    for df in us_models.values():
        df["split"] = df["origin_date"].map(us_split_map)

    us_pairs = [
        ("primary", "timesfm3_ed", "lgbm_ed", False),
        ("primary", "timesfm3_ed", "chronos2_uni", False),
        ("primary", "timesfm3_ed", "chronos2_ed", False),
        ("primary", "timesfm3_ed", "arimax_uni", False),
        ("primary", "timesfm3_ed", "arimax_ed", False),
        ("primary", "timesfm3_ed", "flusight_ens", True),
        ("primary", "timesfm3_uni", "flusight_ens", True),
        ("primary", "timesfm3_uni", "timesfm25_uni", False),
        ("primary", "chronos2_uni", "lgbm_ed", False),
        ("primary", "chronos2_uni", "arimax_uni", False),
        ("covariate", "timesfm3_env", "timesfm3_uni", False),
        ("covariate", "timesfm3_ed", "timesfm3_uni", False),
        ("covariate", "timesfm3_ed", "timesfm3_env", False),
        ("covariate", "chronos2_ed", "chronos2_uni", False),
        ("covariate", "lgbm_ed", "lgbm_uni", False),
        ("scarcity", "timesfm3_uni", "lgbm_ed_26w", False),
        ("scarcity", "timesfm3_uni", "lgbm_ed_52w", False),
        ("scarcity", "timesfm3_uni", "lgbm_ed_104w", False),
        ("scarcity", "chronos2_uni", "lgbm_ed_26w", False),
        ("scarcity", "chronos2_uni", "lgbm_ed_52w", False),
    ]

    us_rows = []
    for split_val in ("retrospective", "prospective"):
        for hg, hset, hlag in (("h1_4", PRIMARY_HORIZONS, 4), ("h5_8", SECONDARY_HORIZONS, 8)):
            for fam, ka, kb, fs_only in us_pairs:
                if kb == "flusight_ens" and hg == "h5_8":
                    continue
                dfa = us_models[ka]
                dfb = us_models[kb]
                sa = dfa.loc[(dfa["split"] == split_val) & dfa["horizon"].isin(hset) & (dfa["region"] != "US")]
                sb = dfb.loc[(dfb["split"] == split_val) & dfb["horizon"].isin(hset) & (dfb["region"] != "US")]
                if fs_only:
                    sa = sa.loc[sa["origin_date"].isin(us_fs_set)]
                    sb = sb.loc[sb["origin_date"].isin(us_fs_set)]
                res = paired_wis_comparison(sa, sb, horizon_lag=hlag, block_len=hlag)
                if res["n_obs"] == 0:
                    continue
                us_rows.append({"tier": "tier1_us", "scope": "50_states_DC", "split": split_val, "horizon_group": hg, "family": fam, "model_a": ka, "model_b": kb, "flusight_matched": fs_only, **res})

    df_us = _apply_fdr_by_group(pd.DataFrame(us_rows), ["tier", "scope", "split", "horizon_group"])
    df_us.to_csv(TABLES_DIR / "stats_tier1_us_overall.csv", index=False)

    # --- 2. TIER 1 US BY EPIDEMIC PHASE (Retrospective h1_4) ---
    us_phases = label_epidemic_phases(us_panel, "admissions")[["region", "week_end", "epi_phase"]].rename(columns={"week_end": "target_week_end"})
    phase_pairs = [
        ("timesfm3_ed", "lgbm_ed", False),
        ("timesfm3_ed", "chronos2_uni", False),
        ("timesfm3_ed", "arimax_uni", False),
        ("timesfm3_ed", "flusight_ens", True),
        ("timesfm3_ed", "timesfm3_uni", False),
        ("chronos2_ed", "chronos2_uni", False),
    ]
    ph_rows = []
    for ph in (PHASE_BASELINE, PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE):
        for ka, kb, fs_only in phase_pairs:
            sa = us_models[ka].loc[(us_models[ka]["split"] == "retrospective") & us_models[ka]["horizon"].isin(PRIMARY_HORIZONS) & (us_models[ka]["region"] != "US")].merge(us_phases, on=["region", "target_week_end"], how="left")
            sb = us_models[kb].loc[(us_models[kb]["split"] == "retrospective") & us_models[kb]["horizon"].isin(PRIMARY_HORIZONS) & (us_models[kb]["region"] != "US")].merge(us_phases, on=["region", "target_week_end"], how="left")
            sa = sa.loc[sa["epi_phase"] == ph]
            sb = sb.loc[sb["epi_phase"] == ph]
            if fs_only:
                sa = sa.loc[sa["origin_date"].isin(us_fs_set)]
                sb = sb.loc[sb["origin_date"].isin(us_fs_set)]
            res = paired_wis_comparison(sa, sb, horizon_lag=4, block_len=4)
            if res["n_obs"] == 0:
                continue
            ph_rows.append({"tier": "tier1_us", "scope": "50_states_DC", "split": "retrospective", "horizon_group": "h1_4", "epi_phase": ph, "model_a": ka, "model_b": kb, "flusight_matched": fs_only, **res})
    df_ph = _apply_fdr_by_group(pd.DataFrame(ph_rows), ["epi_phase"])
    df_ph.to_csv(TABLES_DIR / "stats_tier1_us_by_phase.csv", index=False)

    # --- 3. TIER 2 WHO & EXPLICIT ARMENIA-ONLY BREAKDOWN ---
    who_rows, arm_rows = [], []
    who_targets = [
        ("tier2_who_sari", "sari"),
        ("tier2_who_ili", "ili"),
        ("tier2_who_positivity", "positivity_rate"),
    ]
    who_pairs = [
        ("timesfm3_env", "lgbm_env"),
        ("timesfm3_env", "chronos2_env"),
        ("timesfm3_uni", "chronos2_uni"),
        ("timesfm3_env", "arimax_env"),
        ("timesfm3_uni", "timesfm25_uni"),
        ("timesfm3_env", "timesfm3_uni"),
        ("chronos2_env", "chronos2_uni"),
        ("lgbm_env", "lgbm_uni"),
    ]
    for tier, tcol in who_targets:
        wm = {
            "timesfm3_env": _load_pred(tier, tcol, "timesfm_3p0", "env_holiday"),
            "timesfm3_uni": _load_pred(tier, tcol, "timesfm_3p0", "univariate"),
            "timesfm25_uni": _load_pred(tier, tcol, "timesfm_2p5", "univariate"),
            "chronos2_env": _load_pred(tier, tcol, "chronos_2", "env_holiday"),
            "chronos2_uni": _load_pred(tier, tcol, "chronos_2", "univariate"),
            "arimax_env": _load_pred(tier, tcol, "harmonic_arimax", "env_holiday"),
            "lgbm_env": _load_pred(tier, tcol, "lgbm_quantile", "env_holiday"),
            "lgbm_uni": _load_pred(tier, tcol, "lgbm_quantile", "univariate"),
        }
        for df in wm.values():
            df["split"] = df["origin_date"].map(who_split_map)

        for split_val in ("retrospective", "prospective"):
            for hg, hset, hlag in (("h1_4", PRIMARY_HORIZONS, 4), ("h5_8", SECONDARY_HORIZONS, 8)):
                for ka, kb in who_pairs:
                    sa_all = wm[ka].loc[(wm[ka]["split"] == split_val) & wm[ka]["horizon"].isin(hset)]
                    sb_all = wm[kb].loc[(wm[kb]["split"] == split_val) & wm[kb]["horizon"].isin(hset)]
                    res_w = paired_wis_comparison(sa_all, sb_all, horizon_lag=hlag, block_len=hlag)
                    if res_w["n_obs"] > 0:
                        who_rows.append({"tier": tier, "target": tcol, "scope": "all_WHO", "split": split_val, "horizon_group": hg, "model_a": ka, "model_b": kb, **res_w})
                    sa_arm = sa_all.loc[sa_all["region"] == "ARM"]
                    sb_arm = sb_all.loc[sb_all["region"] == "ARM"]
                    res_a = paired_wis_comparison(sa_arm, sb_arm, horizon_lag=hlag, block_len=hlag)
                    if res_a["n_obs"] > 0:
                        arm_rows.append({"tier": tier, "target": tcol, "scope": "ARM_only", "split": split_val, "horizon_group": hg, "model_a": ka, "model_b": kb, **res_a})

    df_who = _apply_fdr_by_group(pd.DataFrame(who_rows), ["tier", "split", "horizon_group"])
    df_arm = _apply_fdr_by_group(pd.DataFrame(arm_rows), ["tier", "split", "horizon_group"])
    df_who.to_csv(TABLES_DIR / "stats_tier2_who_overall.csv", index=False)
    df_arm.to_csv(TABLES_DIR / "stats_tier2_armenia_only.csv", index=False)

    # --- 4. PROSPECTIVE vs RETROSPECTIVE RANKINGS (US 50 states+DC & ARM only, h1_4) ---
    rk_rows = []
    us_scales = compute_region_scales(us_panel, "admissions")
    for label, df in us_models.items():
        if label.startswith("lgbm_ed_"):
            continue
        row = {"tier": "tier1_us", "scope": "50_states_DC", "model_key": label}
        for sp in ("retrospective", "prospective"):
            sub = df.loc[(df["split"] == sp) & df["horizon"].isin(PRIMARY_HORIZONS) & (df["region"] != "US")]
            if label == "flusight_ens":
                sub = sub.loc[sub["origin_date"].isin(us_fs_set)]
            sc = score_predictions_df(sub, scales=us_scales).iloc[0]
            row[f"wis_{sp}"] = float(sc["wis"])
            row[f"mase_{sp}"] = float(sc["mase"])
            row[f"cov80_{sp}"] = float(sc["cov_80"])
        rk_rows.append(row)
    rk_us = pd.DataFrame(rk_rows)
    rk_us["rank_retro"] = rk_us["wis_retrospective"].rank().astype(int)
    rk_us["rank_prosp"] = rk_us["wis_prospective"].rank().astype(int)
    rk_us["rank_shift"] = rk_us["rank_retro"] - rk_us["rank_prosp"]
    rk_us = rk_us.sort_values("rank_retro")

    rk_all = [rk_us]
    for tier, tcol in who_targets:
        sc_map = compute_region_scales(who_panel, tcol)
        t_rows = []
        for lbl, mname, cov in [
            ("timesfm3_env", "timesfm_3p0", "env_holiday"),
            ("timesfm3_uni", "timesfm_3p0", "univariate"),
            ("timesfm25_uni", "timesfm_2p5", "univariate"),
            ("chronos2_env", "chronos_2", "env_holiday"),
            ("chronos2_uni", "chronos_2", "univariate"),
            ("arimax_env", "harmonic_arimax", "env_holiday"),
            ("lgbm_env", "lgbm_quantile", "env_holiday"),
            ("lgbm_uni", "lgbm_quantile", "univariate"),
        ]:
            df = _load_pred(tier, tcol, mname, cov)
            df["split"] = df["origin_date"].map(who_split_map)
            r = {"tier": tier, "scope": "ARM_only", "model_key": lbl}
            for sp in ("retrospective", "prospective"):
                sub = df.loc[(df["split"] == sp) & df["horizon"].isin(PRIMARY_HORIZONS) & (df["region"] == "ARM")]
                sc = score_predictions_df(sub, scales=sc_map).iloc[0]
                r[f"wis_{sp}"] = float(sc["wis"])
                r[f"mase_{sp}"] = float(sc["mase"])
                r[f"cov80_{sp}"] = float(sc["cov_80"])
            t_rows.append(r)
        t_df = pd.DataFrame(t_rows)
        t_df["rank_retro"] = t_df["wis_retrospective"].rank().astype(int)
        t_df["rank_prosp"] = t_df["wis_prospective"].rank().astype(int)
        t_df["rank_shift"] = t_df["rank_retro"] - t_df["rank_prosp"]
        rk_all.append(t_df.sort_values("rank_retro"))
    pd.concat(rk_all, ignore_index=True).to_csv(TABLES_DIR / "prospective_vs_retrospective_rankings.csv", index=False)

    pd.set_option("display.max_columns", 20); pd.set_option("display.width", 220)
    print("\n=== TIER 1 US (50 states+DC) | RETROSPECTIVE h=1..4 | PAIRED WIS TESTS (BH-FDR) ===")
    show_cols = ["model_a", "model_b", "n_origins", "wis_a", "wis_b", "mean_diff", "rel_diff_pct", "ci95_low", "ci95_high", "dm_stat", "dm_q_fdr", "wilcoxon_q_fdr"]
    print(df_us.loc[(df_us["split"] == "retrospective") & (df_us["horizon_group"] == "h1_4"), show_cols].round(4).to_string(index=False))

    print("\n=== TIER 1 US | PHASE-STRATIFIED (timesfm3_ed vs lgbm_ed / flusight_ens / chronos2_uni) ===")
    print(df_ph.loc[df_ph["model_b"].isin(["lgbm_ed", "flusight_ens", "chronos2_uni"]), ["epi_phase", *show_cols]].round(4).to_string(index=False))

    print("\n=== TIER 2 ARMENIA ONLY | RETROSPECTIVE h=1..4 | PAIRED WIS TESTS (BH-FDR) ===")
    print(df_arm.loc[(df_arm["split"] == "retrospective") & (df_arm["horizon_group"] == "h1_4"), ["tier", *show_cols]].round(4).to_string(index=False))

    print("\n=== PROSPECTIVE vs RETROSPECTIVE RANKINGS (US 50 states+DC, h=1..4) ===")
    print(rk_us[["model_key", "wis_retrospective", "rank_retro", "wis_prospective", "rank_prosp", "rank_shift", "cov80_retrospective", "cov80_prospective"]].round(3).to_string(index=False))
    print(f"\nSaved 5 statistical tables to {TABLES_DIR}/")


if __name__ == "__main__":
    main()
