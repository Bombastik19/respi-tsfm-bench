"""Gate 4 validation & unified, strictly tier/split/horizon-separated leaderboards.

Validates all 62 prediction Parquets in `results/predictions/` (40 Phase 3 baselines +
22 Phase 4 TSFMs) for schema, non-negativity, monotonicity, zero NaN quantiles, and
origin completeness, then emits:
  - results/gate4_unified_leaderboard.csv   (Tier 1 US states vs US national + Tier 2 WHO)
  - results/gate4_armenia_leaderboard.csv   (Armenia ARM-only across SARI, ILI, positivity)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd

from src.eval.metrics import score_predictions_df, validate_predictions_df
from src.eval.splits import PRIMARY_HORIZONS, SECONDARY_HORIZONS, get_rolling_origins
from src.models.common import (
    DEFAULT_PREDICTIONS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    TARGET_SPECS,
    checkpoint_path,
    compute_region_scales,
)
from src.models.run_baselines import ALL_MODEL_KEYS, _build_jobs
from src.models.run_tsfm import ALL_TSFM_KEYS, build_tsfm_jobs


def main() -> None:
    pred_dir = DEFAULT_PREDICTIONS_DIR
    us = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    who = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")
    ens = pd.read_parquet(PROCESSED_DIR / "flusight_ensemble_reference.parquet")

    us_orig = get_rolling_origins(us, split="all", flusight_ensemble_df=ens)
    who_orig = get_rolling_origins(who, split="all")
    us_split_map = dict(zip(pd.to_datetime(us_orig["origin_date"]), us_orig["split"]))
    us_fs_set = set(pd.to_datetime(us_orig.loc[us_orig["is_flusight_origin"], "origin_date"]))
    who_split_map = dict(zip(pd.to_datetime(who_orig["origin_date"]), who_orig["split"]))

    expected_b = _build_jobs("all", set(ALL_MODEL_KEYS))
    expected_t = build_tsfm_jobs("all", set(ALL_TSFM_KEYS))
    all_expected = expected_b + expected_t
    expected_names = {
        checkpoint_path(
            pred_dir,
            tier=j["tier"],
            target_col=j["target_col"],
            model=j["model"],
            covariate_set=j["covariate_set"],
            max_history_weeks=j.get("max_history_weeks"),
        ).name: j
        for j in all_expected
    }

    actual_files = sorted(pred_dir.glob("*.parquet"))
    actual_names = {f.name for f in actual_files}
    missing = sorted(set(expected_names) - actual_names)
    extra = sorted(actual_names - set(expected_names))

    print("=" * 96)
    print(f"GATE 4 VALIDATION: Expected={len(expected_names)} | Found={len(actual_files)} | Missing={len(missing)} | Extra={len(extra)}")
    print("=" * 96)
    if missing:
        print("MISSING:", missing)
    if extra:
        print("EXTRA:", extra)

    loaded: dict[str, pd.DataFrame] = {}
    failures: list[tuple[str, str]] = []
    for p in actual_files:
        df = pd.read_parquet(p)
        try:
            validate_predictions_df(df)
            job = expected_names.get(p.name)
            if job is not None:
                exp_orig = (
                    len(us_fs_set)
                    if job["model"] == "flusight_ensemble"
                    else (len(us_orig) if job["tier_arg"] == "US" else len(who_orig))
                )
                got_orig = int(df["origin_date"].nunique())
                if got_orig != exp_orig:
                    raise ValueError(f"origin count mismatch: expected {exp_orig}, got {got_orig}")
            loaded[p.name] = df
        except Exception as exc:  # noqa: BLE001
            failures.append((p.name, str(exc)))

    print(f"Schema / validity / origin-count checks: {len(loaded)}/{len(actual_files)} PASSED | Failures={len(failures)}")
    if failures:
        for name, err in failures:
            print(f"  FAIL {name}: {err}")
        raise SystemExit(1)

    # --- Build unified separated leaderboards ---
    tier_to_panel = {s["tier"]: (us if s["tier_arg"] == "US" else who, s["target_col"], s["tier_arg"]) for s in TARGET_SPECS}
    rows: list[dict[str, Any]] = []
    arm_rows: list[dict[str, Any]] = []

    scales_cache = {t: compute_region_scales(p, tc) for t, (p, tc, _) in tier_to_panel.items()}

    for name, df in sorted(loaded.items()):
        tier = str(df["tier"].iloc[0])
        model = str(df["model"].iloc[0])
        cov = str(df["covariate_set"].iloc[0])
        hist = name.split("__hist", 1)[1].replace(".parquet", "") if "__hist" in name else "full"
        _panel, target_col, tier_arg = tier_to_panel[tier]
        scales = scales_cache[tier]
        s_map = us_split_map if tier_arg == "US" else who_split_map

        work = df.copy()
        work["origin_date"] = pd.to_datetime(work["origin_date"])
        work["split"] = work["origin_date"].map(s_map)

        h_groups = [("h1_4", PRIMARY_HORIZONS)]
        if model != "flusight_ensemble":
            h_groups.append(("h5_8", SECONDARY_HORIZONS))

        for split_val in ("retrospective", "prospective"):
            s_sub = work.loc[work["split"] == split_val]
            if s_sub.empty:
                continue
            for hg, h_set in h_groups:
                h_sub = s_sub.loc[s_sub["horizon"].isin(h_set)]
                if h_sub.empty:
                    continue

                if tier == "tier1_us":
                    # 1. 50 states + DC (all origins)
                    st = h_sub.loc[h_sub["region"] != "US"]
                    sc = score_predictions_df(st, scales=scales).iloc[0].to_dict()
                    rows.append({"tier": tier, "scope": "50_states_DC", "split": split_val, "origin_set": "all", "horizon_group": hg, "model": model, "covariate_set": cov, "history": hist, **sc})
                    # 2. 50 states + DC (matched FluSight origins)
                    if hg == "h1_4":
                        st_fs = st.loc[st["origin_date"].isin(us_fs_set)]
                        if not st_fs.empty:
                            sc_fs = score_predictions_df(st_fs, scales=scales).iloc[0].to_dict()
                            rows.append({"tier": tier, "scope": "50_states_DC", "split": split_val, "origin_set": "flusight_matched", "horizon_group": hg, "model": model, "covariate_set": cov, "history": hist, **sc_fs})
                    # 3. US National alone
                    nat = h_sub.loc[h_sub["region"] == "US"]
                    if not nat.empty:
                        sc_nat = score_predictions_df(nat, scales=scales).iloc[0].to_dict()
                        rows.append({"tier": tier, "scope": "US_national", "split": split_val, "origin_set": "all", "horizon_group": hg, "model": model, "covariate_set": cov, "history": hist, **sc_nat})
                else:
                    # Tier 2 WHO: All non-null countries
                    sc_w = score_predictions_df(h_sub, scales=scales).iloc[0].to_dict()
                    rows.append({"tier": tier, "scope": "all_WHO", "split": split_val, "origin_set": "all", "horizon_group": hg, "model": model, "covariate_set": cov, "history": hist, **sc_w})
                    # Tier 2 WHO: Armenia (ARM) only
                    arm = h_sub.loc[h_sub["region"] == "ARM"]
                    if not arm.empty:
                        sc_a = score_predictions_df(arm, scales=scales).iloc[0].to_dict()
                        arm_rows.append({"tier": tier, "target": target_col, "split": split_val, "horizon_group": hg, "model": model, "covariate_set": cov, **sc_a})

    lb = pd.DataFrame(rows).sort_values(["tier", "scope", "split", "origin_set", "horizon_group", "wis"]).reset_index(drop=True)
    arm_lb = pd.DataFrame(arm_rows).sort_values(["tier", "split", "horizon_group", "wis"]).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lb_path = RESULTS_DIR / "gate4_unified_leaderboard.csv"
    arm_path = RESULTS_DIR / "gate4_armenia_leaderboard.csv"
    lb.to_csv(lb_path, index=False)
    arm_lb.to_csv(arm_path, index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    cols_show = ["model", "covariate_set", "history", "n", "wis", "mae", "mase", "cov_80", "width_80"]

    print("\n--- TIER 1 US (50 states+DC) | RETROSPECTIVE h=1..4 | MATCHED 85 FLUSIGHT ORIGINS ---")
    sub = lb[(lb["tier"] == "tier1_us") & (lb["scope"] == "50_states_DC") & (lb["split"] == "retrospective") & (lb["origin_set"] == "flusight_matched") & (lb["horizon_group"] == "h1_4") & (lb["history"] == "full")]
    print(sub[cols_show].to_string(index=False))

    print("\n--- TIER 1 US NATIONAL | RETROSPECTIVE h=1..4 | ALL 101 ORIGINS ---")
    sub = lb[(lb["tier"] == "tier1_us") & (lb["scope"] == "US_national") & (lb["split"] == "retrospective") & (lb["horizon_group"] == "h1_4") & (lb["history"] == "full")]
    print(sub[cols_show].head(10).to_string(index=False))

    print("\n--- TIER 1 DATA-SCARCITY CROSSOVER (50 states+DC | RETROSPECTIVE h=1..4 | ALL 101 ORIGINS) ---")
    sub = lb[(lb["tier"] == "tier1_us") & (lb["scope"] == "50_states_DC") & (lb["split"] == "retrospective") & (lb["origin_set"] == "all") & (lb["horizon_group"] == "h1_4")]
    sc_mask = (sub["model"].isin(["timesfm_3p0", "timesfm_2p5", "chronos_2"]) & (sub["covariate_set"] == "univariate")) | (sub["model"] == "lgbm_quantile") & (sub["covariate_set"] == "env_holiday_ed")
    print(sub.loc[sc_mask, cols_show].sort_values("wis").to_string(index=False))

    print("\n--- TIER 2 ARMENIA (ARM ONLY) | RETROSPECTIVE h=1..4 ---")
    for tier in ("tier2_who_sari", "tier2_who_ili", "tier2_who_positivity"):
        sub = arm_lb[(arm_lb["tier"] == tier) & (arm_lb["split"] == "retrospective") & (arm_lb["horizon_group"] == "h1_4")]
        print(f"\n[{tier}]")
        print(sub[["model", "covariate_set", "n", "wis", "mae", "mase", "cov_80", "width_80"]].to_string(index=False))

    print(f"\nSaved:\n  - {lb_path}\n  - {arm_path}")


if __name__ == "__main__":
    main()
