"""Clinical error analysis dossier: 5 largest forecast misses in Tier 1 (US) & Tier 2 (Armenia + WHO Europe).

Enriches each distinct miss event (deduplicated per model-region-target_week_end on h=1..4) with:
  - Epidemic phase (evaluation-only)
  - Nearby public holidays (±1 week of origin_date & target_week_end from configs/holidays.csv)
  - Leading/virological context: US ED visit % shift; WHO FluNet positivity, specimen volume,
    and viral subtypes (INF_A, INF_B, AH1N12009, AH3) from data/raw/who_flunet_2021_2026.csv
  - Environmental anomalies: PM2.5 & temperature with region-specific z-scores
  - Objective rule-based clinical error tag

Outputs:
  - results/tables/clinical_error_dossier.csv
  - results/tables/clinical_error_dossier.md
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
from epiweeks import Week

from src.eval.metrics import DECILE_COLS, decile_wis
from src.eval.phases import PHASE_DECLINE, PHASE_ONSET, PHASE_PEAK, label_epidemic_phases
from src.eval.splits import PRIMARY_HORIZONS
from src.models.common import DEFAULT_PREDICTIONS_DIR, PROCESSED_DIR, RESULTS_DIR, checkpoint_path

CONFIGS_DIR = Path(_REPO_ROOT) / "configs"
RAW_DIR = Path(_REPO_ROOT) / "data" / "raw"
TABLES_DIR = RESULTS_DIR / "tables"


def _load_flunet_subtypes() -> pd.DataFrame:
    raw = pd.read_csv(RAW_DIR / "who_flunet_2021_2026.csv", low_memory=False)
    raw["region"] = raw["COUNTRY_CODE"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(raw["MMWR_WEEKSTARTDATE"], errors="coerce").fillna(
        pd.to_datetime(raw["ISO_WEEKSTARTDATE"], errors="coerce")
    )
    raw = raw.loc[d.notna()].copy()
    d = d.loc[d.notna()]
    raw["target_week_end"] = [pd.Timestamp(Week.fromdate(ts.date()).enddate()) for ts in d]
    cols = [c for c in ("INF_A", "INF_B", "AH1N12009", "AH3", "SPEC_PROCESSED_NB") if c in raw.columns]
    for c in cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    return raw.groupby(["region", "target_week_end"], as_index=False)[cols].sum(min_count=1)


def _nearby_holidays(hol_df: pd.DataFrame, region_group: str, dt: pd.Timestamp) -> str:
    sub = hol_df.loc[
        (hol_df["region_group"] == region_group)
        & (hol_df["is_holiday"] == 1)
        & (hol_df["week_end"] >= dt - pd.Timedelta(days=7))
        & (hol_df["week_end"] <= dt + pd.Timedelta(days=7))
    ]
    names = []
    for s in sub["holiday_names"].dropna().astype(str):
        for part in s.split(";"):
            p = part.strip()
            if p and p not in names:
                names.append(p)
    return "; ".join(names)


def _add_env_zscores(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["week_end"] = pd.to_datetime(df["week_end"])
    for col, zcol in (("pm25_mean", "pm25_z"), ("temp_mean", "temp_z")):
        g_mean = df.groupby("region")[col].transform("mean")
        g_std = df.groupby("region")[col].transform("std").replace(0.0, np.nan)
        df[zcol] = (df[col] - g_mean) / g_std
    return df


def _classify_miss(row: dict[str, Any], tier_group: str) -> str:
    tags = []
    if row["holiday_near_target"] or row["holiday_near_origin"]:
        tags.append("holiday_reporting_distortion")
    if row["signed_error"] < 0 and row["epi_phase"] in (PHASE_PEAK, PHASE_ONSET):
        tags.append("surge_peak_undershoot")
    elif row["signed_error"] > 0 and row["epi_phase"] == PHASE_DECLINE:
        tags.append("post_peak_overshoot")
    elif row["signed_error"] > 0 and row["epi_phase"] == PHASE_PEAK:
        tags.append("peak_timing_or_magnitude_overshoot")
    if pd.notna(row.get("pm25_z")) and row["pm25_z"] > 1.5:
        tags.append("pm25_inversion_anomaly")
    if pd.notna(row.get("temp_z")) and row["temp_z"] < -1.5:
        tags.append("cold_snap_anomaly")
    if tier_group != "US":
        if pd.notna(row.get("flunet_total")) and row["flunet_total"] < 20 and row["target"] == "positivity_rate":
            tags.append("low_specimen_denominator_noise")
        if pd.notna(row.get("positivity_delta")) and abs(row["positivity_delta"]) >= 0.15:
            tags.append("viral_positivity_shift")
    else:
        if pd.notna(row.get("ed_pct_delta")) and abs(row["ed_pct_delta"]) >= 2.0:
            tags.append("ed_surge_shift")
    return " | ".join(tags) if tags else "structural_turning_point_miss"


def _extract_top_misses(
    pred_df: pd.DataFrame,
    panel_z: pd.DataFrame,
    phase_df: pd.DataFrame,
    hol_df: pd.DataFrame,
    subtypes_df: pd.DataFrame | None,
    *,
    tier_group: str,
    target_col: str,
    regions_keep: set[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    df = pred_df.copy()
    df["origin_date"] = pd.to_datetime(df["origin_date"])
    df["target_week_end"] = df["origin_date"] + pd.to_timedelta(7 * df["horizon"].astype(int), unit="D")
    df = df.loc[df["horizon"].isin(PRIMARY_HORIZONS) & np.isfinite(df["y_true"])].copy()
    if regions_keep is not None:
        df = df.loc[df["region"].isin(regions_keep)].copy()
    if df.empty:
        return []

    df["wis"] = decile_wis(df["y_true"].to_numpy(), df[DECILE_COLS].to_numpy())
    df["signed_error"] = df["q0.5"] - df["y_true"]
    df["abs_error"] = df["signed_error"].abs()
    df["in_80_pi"] = (df["y_true"] >= df["q0.1"]) & (df["y_true"] <= df["q0.9"])

    # Deduplicate to 5 distinct epidemiological target events (worst horizon per region-target_week_end)
    top = df.sort_values("wis", ascending=False).drop_duplicates(["region", "target_week_end"], keep="first").head(top_k)

    # Index context lookups
    ctx_idx = panel_z.set_index(["region", "week_end"])
    ph_idx = phase_df.set_index(["region", "week_end"])["epi_phase"].to_dict()
    sub_idx = subtypes_df.set_index(["region", "target_week_end"]) if subtypes_df is not None else None

    rows = []
    for r in top.itertuples(index=False):
        rg = "US" if tier_group == "US" else r.region
        t_key = (r.region, r.target_week_end)
        o_key = (r.region, r.origin_date)
        t_ctx = ctx_idx.loc[t_key] if t_key in ctx_idx.index else None
        o_ctx = ctx_idx.loc[o_key] if o_key in ctx_idx.index else None

        rec: dict[str, Any] = {
            "cohort": tier_group,
            "tier": r.tier,
            "target": target_col,
            "model": r.model,
            "covariate_set": r.covariate_set,
            "region": r.region,
            "origin_date": r.origin_date.date().isoformat(),
            "target_week_end": r.target_week_end.date().isoformat(),
            "horizon": int(r.horizon),
            "epi_phase": ph_idx.get(t_key, "unknown"),
            "y_true": round(float(r.y_true), 3),
            "q0.5": round(float(df.loc[df["region"].eq(r.region) & df["origin_date"].eq(r.origin_date) & df["horizon"].eq(r.horizon), "q0.5"].iloc[0]), 3),
            "q0.1": round(float(df.loc[df["region"].eq(r.region) & df["origin_date"].eq(r.origin_date) & df["horizon"].eq(r.horizon), "q0.1"].iloc[0]), 3),
            "q0.9": round(float(df.loc[df["region"].eq(r.region) & df["origin_date"].eq(r.origin_date) & df["horizon"].eq(r.horizon), "q0.9"].iloc[0]), 3),
            "in_80_pi": bool(r.in_80_pi),
            "wis": round(float(r.wis), 3),
            "abs_error": round(float(r.abs_error), 3),
            "signed_error": round(float(r.signed_error), 3),
            "direction": "under_pred" if r.signed_error < 0 else "over_pred",
            "holiday_near_origin": _nearby_holidays(hol_df, rg, r.origin_date),
            "holiday_near_target": _nearby_holidays(hol_df, rg, r.target_week_end),
            "pm25_mean": round(float(t_ctx["pm25_mean"]), 2) if (t_ctx is not None and pd.notna(t_ctx["pm25_mean"])) else np.nan,
            "pm25_z": round(float(t_ctx["pm25_z"]), 2) if (t_ctx is not None and pd.notna(t_ctx["pm25_z"])) else np.nan,
            "temp_mean": round(float(t_ctx["temp_mean"]), 2) if (t_ctx is not None and pd.notna(t_ctx["temp_mean"])) else np.nan,
            "temp_z": round(float(t_ctx["temp_z"]), 2) if (t_ctx is not None and pd.notna(t_ctx["temp_z"])) else np.nan,
        }

        if tier_group == "US":
            ed_o = float(o_ctx["ed_pct"]) if (o_ctx is not None and pd.notna(o_ctx["ed_pct"])) else np.nan
            ed_t = float(t_ctx["ed_pct"]) if (t_ctx is not None and pd.notna(t_ctx["ed_pct"])) else np.nan
            rec["ed_pct_origin"] = round(ed_o, 2) if np.isfinite(ed_o) else np.nan
            rec["ed_pct_target"] = round(ed_t, 2) if np.isfinite(ed_t) else np.nan
            rec["ed_pct_delta"] = round(ed_t - ed_o, 2) if (np.isfinite(ed_o) and np.isfinite(ed_t)) else np.nan
        else:
            pos_o = float(o_ctx["positivity_rate"]) if (o_ctx is not None and pd.notna(o_ctx["positivity_rate"])) else np.nan
            pos_t = float(t_ctx["positivity_rate"]) if (t_ctx is not None and pd.notna(t_ctx["positivity_rate"])) else np.nan
            ft_t = float(t_ctx["flunet_total"]) if (t_ctx is not None and pd.notna(t_ctx["flunet_total"])) else np.nan
            rec["positivity_origin"] = round(pos_o, 3) if np.isfinite(pos_o) else np.nan
            rec["positivity_target"] = round(pos_t, 3) if np.isfinite(pos_t) else np.nan
            rec["positivity_delta"] = round(pos_t - pos_o, 3) if (np.isfinite(pos_o) and np.isfinite(pos_t)) else np.nan
            rec["flunet_total"] = round(ft_t, 1) if np.isfinite(ft_t) else np.nan
            if sub_idx is not None and t_key in sub_idx.index:
                st = sub_idx.loc[t_key]
                rec["inf_a"] = float(st["INF_A"]) if pd.notna(st["INF_A"]) else np.nan
                rec["inf_b"] = float(st["INF_B"]) if pd.notna(st["INF_B"]) else np.nan
                rec["ah1n1"] = float(st["AH1N12009"]) if pd.notna(st["AH1N12009"]) else np.nan
                rec["ah3"] = float(st["AH3"]) if pd.notna(st["AH3"]) else np.nan

        rec["clinical_tag"] = _classify_miss(rec, tier_group)
        rows.append(rec)
    return rows


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    us_panel = _add_env_zscores(pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet"))
    who_panel = _add_env_zscores(pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet"))
    hol_df = pd.read_csv(CONFIGS_DIR / "holidays.csv")
    hol_df["week_end"] = pd.to_datetime(hol_df["week_end"])
    subtypes_df = _load_flunet_subtypes()

    us_phases = label_epidemic_phases(us_panel, "admissions")
    who_sari_phases = label_epidemic_phases(who_panel, "sari")
    who_ili_phases = label_epidemic_phases(who_panel, "ili")
    who_pos_phases = label_epidemic_phases(who_panel, "positivity_rate")

    us_states = set(us_panel["region"].unique()) - {"US"}
    who_comps = set(who_panel["region"].unique()) - {"ARM"}

    all_rows: list[dict[str, Any]] = []

    # Tier 1 US (50 states + DC)
    for model, cov in [
        ("timesfm_3p0", "env_holiday_ed"),
        ("chronos_2", "univariate"),
        ("lgbm_quantile", "env_holiday_ed"),
    ]:
        p = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier="tier1_us", target_col="admissions", model=model, covariate_set=cov)
        all_rows.extend(_extract_top_misses(pd.read_parquet(p), us_panel, us_phases, hol_df, None, tier_group="US", target_col="admissions", regions_keep=us_states, top_k=5))

    # Tier 2 Armenia (ARM specifically across SARI, ILI, positivity)
    for tier, tcol, ph_df in [
        ("tier2_who_sari", "sari", who_sari_phases),
        ("tier2_who_ili", "ili", who_ili_phases),
        ("tier2_who_positivity", "positivity_rate", who_pos_phases),
    ]:
        for model, cov in [
            ("timesfm_3p0", "env_holiday" if tcol != "positivity_rate" else "univariate"),
            ("chronos_2", "env_holiday" if tcol == "sari" else "univariate"),
            ("lgbm_quantile", "env_holiday" if tcol == "sari" else "univariate"),
        ]:
            p = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier=tier, target_col=tcol, model=model, covariate_set=cov)
            all_rows.extend(_extract_top_misses(pd.read_parquet(p), who_panel, ph_df, hol_df, subtypes_df, tier_group="ARM", target_col=tcol, regions_keep={"ARM"}, top_k=5))

    # Tier 2 WHO Europe comparators (SARI & ILI)
    for tier, tcol, ph_df in [
        ("tier2_who_sari", "sari", who_sari_phases),
        ("tier2_who_ili", "ili", who_ili_phases),
    ]:
        for model, cov in [
            ("timesfm_3p0", "env_holiday"),
            ("chronos_2", "univariate"),
            ("lgbm_quantile", "env_holiday"),
        ]:
            p = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier=tier, target_col=tcol, model=model, covariate_set=cov)
            all_rows.extend(_extract_top_misses(pd.read_parquet(p), who_panel, ph_df, hol_df, subtypes_df, tier_group="WHO_Europe_Comparators", target_col=tcol, regions_keep=who_comps, top_k=5))

    dossier = pd.DataFrame(all_rows)
    csv_path = TABLES_DIR / "clinical_error_dossier.csv"
    md_path = TABLES_DIR / "clinical_error_dossier.md"
    dossier.to_csv(csv_path, index=False)

    # Emit clean Markdown dossier
    lines = ["# Clinical Error Analysis Dossier (Top 5 Distinct Misses, `h=1..4`)\n"]
    for (cohort, target), grp in dossier.groupby(["cohort", "target"], sort=False):
        lines.append(f"## {cohort} — `{target}`\n")
        for (model, cov), mg in grp.groupby(["model", "covariate_set"], sort=False):
            lines.append(f"### `{model}` (`{cov}`)\n")
            if cohort == "US":
                lines.append("| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | ED Δ% | PM2.5 (z) | Temp °C (z) | Tag |")
                lines.append("|---|---|---|---:|---|---:|---|---:|---|---|---:|---|---|---|")
                for _, r in mg.iterrows():
                    hol = r["holiday_near_target"] or r["holiday_near_origin"] or "—"
                    lines.append(f"| {r['region']} | {r['origin_date']} | {r['target_week_end']} | {r['horizon']} | `{r['epi_phase']}` | {r['y_true']:.0f} | {r['q0.5']:.0f} [{r['q0.1']:.0f}, {r['q0.9']:.0f}] | {r['wis']:.1f} | {r['direction']} | {hol} | {r['ed_pct_delta']} | {r['pm25_mean']} ({r['pm25_z']}) | {r['temp_mean']} ({r['temp_z']}) | `{r['clinical_tag']}` |")
            else:
                lines.append("| Region | Origin | Target Week | h | Phase | y_true | q0.5 [q0.1, q0.9] | WIS | Dir | Holiday | Pos (Δ) | FluNet N | A/B (H1/H3) | PM2.5 (z) | Temp °C (z) | Tag |")
                lines.append("|---|---|---|---:|---|---:|---|---:|---|---|---|---:|---|---|---|---|")
                for _, r in mg.iterrows():
                    hol = r["holiday_near_target"] or r["holiday_near_origin"] or "—"
                    sub_str = f"{r['inf_a']}/{r['inf_b']} ({r['ah1n1']}/{r['ah3']})"
                    lines.append(f"| {r['region']} | {r['origin_date']} | {r['target_week_end']} | {r['horizon']} | `{r['epi_phase']}` | {r['y_true']:.3g} | {r['q0.5']:.3g} [{r['q0.1']:.3g}, {r['q0.9']:.3g}] | {r['wis']:.3g} | {r['direction']} | {hol} | {r['positivity_target']} ({r['positivity_delta']}) | {r['flunet_total']} | {sub_str} | {r['pm25_mean']} ({r['pm25_z']}) | {r['temp_mean']} ({r['temp_z']}) | `{r['clinical_tag']}` |")
            lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Saved clinical error dossier ({len(dossier)} rows):")
    print(f"  - {csv_path}")
    print(f"  - {md_path}")
    # Quick preview of ARM SARI & US TimesFM 3.0 top 5
    print("\n--- US timesfm_3p0 (env_holiday_ed) Top 5 Misses ---")
    print(dossier.loc[(dossier["cohort"] == "US") & (dossier["model"] == "timesfm_3p0"), ["region", "origin_date", "target_week_end", "horizon", "epi_phase", "y_true", "q0.5", "wis", "holiday_near_target", "clinical_tag"]].to_string(index=False))
    print("\n--- ARM SARI timesfm_3p0 (env_holiday) Top 5 Misses ---")
    print(dossier.loc[(dossier["cohort"] == "ARM") & (dossier["target"] == "sari") & (dossier["model"] == "timesfm_3p0"), ["region", "origin_date", "target_week_end", "horizon", "epi_phase", "y_true", "q0.5", "wis", "holiday_near_target", "clinical_tag"]].to_string(index=False))


if __name__ == "__main__":
    main()
