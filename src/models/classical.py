"""Classical per-region baselines via statsforecast: AutoETS and Harmonic ARIMAX.

Strictly causal: every transform, missing-gap handling, standardization, and model fit
runs solely inside `slice_origin_window(panel_df, origin_date)` (`week_end <= origin_date`).
"""

from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS

from src.eval.metrics import DECILE_COLS, enforce_valid_quantiles
from src.eval.splits import ALL_HORIZONS, _load_holiday_lookup, extract_evaluation_targets, slice_origin_window
from src.models.common import ARIMAX_ENV_PAST_COLS, finalize_predictions_df

SF_LEVELS = [20, 40, 60, 80]
MIN_OBS = 16


def _prepare_causal_target(grp: pd.DataFrame, target_col: str, is_rate_target: bool) -> pd.DataFrame | None:
    """Start at first finite obs <= origin_date; linearly interpolate strictly internal gaps and ffill tail."""
    y_raw = pd.to_numeric(grp[target_col], errors="coerce").to_numpy(dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(y_raw))
    if finite_idx.size < MIN_OBS:
        return None
    sub = grp.iloc[finite_idx[0] :].copy().reset_index(drop=True)
    s = pd.to_numeric(sub[target_col], errors="coerce")
    # Strictly internal linear interpolation + causal forward fill only (never bfill past first finite!)
    s = s.interpolate(method="linear", limit_area="inside").ffill()
    y_clean = s.to_numpy(dtype=float)
    if is_rate_target:
        sub["y"] = np.clip(y_clean, 0.0, 1.0)
    else:
        sub["y"] = np.log1p(np.maximum(y_clean, 0.0))
    return sub


def _extract_sf_deciles(fc_row: pd.Series, model_name: str, is_rate_target: bool) -> np.ndarray:
    """Extract q0.1..q0.9 from statsforecast forecast columns for level=[20, 40, 60, 80]."""
    raw = np.array(
        [
            fc_row[f"{model_name}-lo-80"],
            fc_row[f"{model_name}-lo-60"],
            fc_row[f"{model_name}-lo-40"],
            fc_row[f"{model_name}-lo-20"],
            fc_row[model_name],
            fc_row[f"{model_name}-hi-20"],
            fc_row[f"{model_name}-hi-40"],
            fc_row[f"{model_name}-hi-60"],
            fc_row[f"{model_name}-hi-80"],
        ],
        dtype=float,
    )
    if not np.isfinite(raw).all():
        center = float(fc_row[model_name]) if np.isfinite(fc_row[model_name]) else 0.0
        raw = np.where(np.isfinite(raw), raw, center)
    if is_rate_target:
        q = np.clip(raw, 0.0, 1.0)
    else:
        q = np.expm1(np.clip(raw, -5.0, 20.0))
    return enforce_valid_quantiles(q[None, :])[0]


def _fourier_features(epiweeks: pd.Series, k_max: int) -> dict[str, np.ndarray]:
    wk = epiweeks.astype(int).to_numpy() % 100
    feats: dict[str, np.ndarray] = {}
    for k in range(1, k_max + 1):
        angle = 2.0 * np.pi * k * wk / 52.1775
        feats[f"fourier_sin_{k}"] = np.sin(angle)
        feats[f"fourier_cos_{k}"] = np.cos(angle)
    return feats


def _fallback_persistence_deciles(y_model: np.ndarray, h: int, is_rate_target: bool) -> np.ndarray:
    """Safe causal fallback only if statsforecast raises a numerical exception."""
    last = float(y_model[-1])
    diffs = np.diff(y_model)
    diffs = diffs[np.isfinite(diffs)]
    sigma = float(np.std(diffs)) if diffs.size > 1 else 0.1
    z_q = np.array([-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816])
    raw = last + z_q * sigma * np.sqrt(float(h))
    if is_rate_target:
        return enforce_valid_quantiles(np.clip(raw, 0.0, 1.0)[None, :])[0]
    return enforce_valid_quantiles(np.expm1(np.clip(raw, -5.0, 20.0))[None, :])[0]


def run_autoets(
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    *,
    tier: str,
    target_col: str,
    tier_arg: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    is_rate_target: bool = False,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Per-region AutoETS (season_length=52 if >=104 wks else season_length=1 ZZN)."""
    horizon_list = tuple(int(h) for h in horizons)
    max_h = max(horizon_list)
    hol_lookup = _load_holiday_lookup()
    pred_rows: list[dict] = []
    n_fallbacks = 0

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(
            panel_df,
            orig_ts,
            tier=tier_arg,
            horizons=horizon_list,
            holiday_lookup=hol_lookup,
        )
        long_parts: list[pd.DataFrame] = []
        short_parts: list[pd.DataFrame] = []
        fallback_map: dict[str, np.ndarray] = {}

        for reg, grp in slc.history_df.groupby("region", sort=True):
            prep = _prepare_causal_target(grp, target_col, is_rate_target)
            if prep is None:
                continue
            sf_df = pd.DataFrame({"unique_id": reg, "ds": prep["week_end"], "y": prep["y"]})
            fallback_map[reg] = prep["y"].to_numpy(dtype=float)
            if len(sf_df) >= 104:
                long_parts.append(sf_df)
            else:
                short_parts.append(sf_df)

        fc_frames: list[pd.DataFrame] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for parts, model in (
                (long_parts, AutoETS(season_length=52)),
                (short_parts, AutoETS(season_length=1, model="ZZN")),
            ):
                if not parts:
                    continue
                batch_df = pd.concat(parts, ignore_index=True)
                try:
                    sf = StatsForecast(models=[model], freq="W-SAT", n_jobs=n_jobs)
                    fc = sf.forecast(df=batch_df, h=max_h, level=SF_LEVELS)
                    fc_frames.append(fc)
                except Exception:  # noqa: BLE001
                    # Retry region-by-region to isolate any degenerate series
                    for part in parts:
                        reg = str(part["unique_id"].iloc[0])
                        try:
                            sf_one = StatsForecast(models=[AutoETS(season_length=1, model="ZZN")], freq="W-SAT", n_jobs=1)
                            fc_frames.append(sf_one.forecast(df=part, h=max_h, level=SF_LEVELS))
                        except Exception:  # noqa: BLE001
                            n_fallbacks += 1

        fc_lookup: dict[tuple[str, pd.Timestamp], pd.Series] = {}
        if fc_frames:
            fc_all = pd.concat(fc_frames, ignore_index=True)
            for idx, r in fc_all.iterrows():
                fc_lookup[(str(r["unique_id"]), pd.Timestamp(r["ds"]))] = r

        for reg, y_hist in fallback_map.items():
            for h in horizon_list:
                t_date = orig_ts + pd.Timedelta(days=7 * h)
                row_s = fc_lookup.get((reg, t_date))
                if row_s is not None:
                    q = _extract_sf_deciles(row_s, "AutoETS", is_rate_target)
                else:
                    q = _fallback_persistence_deciles(y_hist, h, is_rate_target)
                rec = {"region": reg, "origin_date": orig_ts, "horizon": h}
                for j, col in enumerate(DECILE_COLS):
                    rec[col] = float(q[j])
                pred_rows.append(rec)

    if n_fallbacks > 0:
        print(f"    [AutoETS] Used persistence fallback on {n_fallbacks} degenerate region-origins.")

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], target_col, horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model="autoets",
        tier=tier,
        covariate_set="univariate",
        is_rate_target=is_rate_target,
    )


def _arimax_dynamic_cols(covariate_set: str) -> tuple[str, ...]:
    if covariate_set == "univariate":
        return ()
    if covariate_set == "env_holiday":
        return ARIMAX_ENV_PAST_COLS
    if covariate_set == "env_holiday_ed":
        return ARIMAX_ENV_PAST_COLS + ("ed_pct",)
    raise ValueError(f"Unknown covariate_set for ARIMAX: {covariate_set!r}")


def _build_region_arimax_frames(
    prep: pd.DataFrame,
    fut_reg: pd.DataFrame,
    *,
    reg: str,
    covariate_set: str,
    fourier_k: int,
    max_h: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal (train_df, x_fut_df) for one region."""
    train = pd.DataFrame({"unique_id": reg, "ds": prep["week_end"], "y": prep["y"]})
    f_hist = _fourier_features(prep["epiweek"], fourier_k)
    for k, v in f_hist.items():
        train[k] = v

    fut_sub = fut_reg.sort_values("horizon").iloc[:max_h].copy()
    x_fut = pd.DataFrame({"unique_id": reg, "ds": fut_sub["week_end"].to_numpy()})
    f_fut = _fourier_features(fut_sub["epiweek"], fourier_k)
    for k, v in f_fut.items():
        x_fut[k] = v

    if covariate_set in ("env_holiday", "env_holiday_ed"):
        h_hol = pd.to_numeric(prep["is_holiday"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        f_hol = pd.to_numeric(fut_sub["is_holiday"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if np.std(h_hol) > 1e-8:
            train["is_holiday"] = h_hol
            x_fut["is_holiday"] = f_hol

    # Past-only dynamic covariates: standardize strictly on history <= origin_date;
    # carry forward last observed standardized value for future horizons (zero future leakage!).
    for col in _arimax_dynamic_cols(covariate_set):
        if col not in prep.columns:
            continue
        vals = pd.to_numeric(prep[col], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(vals)
        if finite.sum() < 8:
            continue
        mean = float(np.mean(vals[finite]))
        std = float(np.std(vals[finite]))
        if not np.isfinite(std) or std < 1e-8:
            continue
        z_vals = np.where(finite, (vals - mean) / std, 0.0)
        last_obs_z = float(z_vals[np.flatnonzero(finite)[-1]])
        train[col] = z_vals
        x_fut[col] = np.full(len(x_fut), last_obs_z, dtype=float)

    return train, x_fut


def run_harmonic_arimax(
    panel_df: pd.DataFrame,
    origins_df: pd.DataFrame,
    *,
    tier: str,
    target_col: str,
    tier_arg: str,
    covariate_set: str,
    horizons: Iterable[int] = ALL_HORIZONS,
    is_rate_target: bool = False,
    fourier_k: int = 2,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Harmonic ARIMAX: AutoARIMA(season_length=1, stepwise=True, approximation=True) + Fourier K=2."""
    horizon_list = tuple(int(h) for h in horizons)
    max_h = max(horizon_list)
    hol_lookup = _load_holiday_lookup()
    pred_rows: list[dict] = []
    n_fallbacks = 0

    for orig_ts in pd.to_datetime(origins_df["origin_date"]):
        slc = slice_origin_window(
            panel_df,
            orig_ts,
            tier=tier_arg,
            horizons=horizon_list,
            holiday_lookup=hol_lookup,
        )
        fut_by_reg = {r: g for r, g in slc.future_known_df.groupby("region", sort=False)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # For covariate tiers, different regions can drop different constant/all-NaN columns;
            # group by exact feature column signature so StatsForecast runs vectorized batches cleanly!
            batches: dict[tuple[str, ...], list[tuple[str, pd.DataFrame, pd.DataFrame, np.ndarray]]] = {}
            for reg, grp in slc.history_df.groupby("region", sort=True):
                prep = _prepare_causal_target(grp, target_col, is_rate_target)
                if prep is None or reg not in fut_by_reg:
                    continue
                train_df, x_fut_df = _build_region_arimax_frames(
                    prep,
                    fut_by_reg[reg],
                    reg=reg,
                    covariate_set=covariate_set,
                    fourier_k=fourier_k,
                    max_h=max_h,
                )
                sig = tuple(train_df.columns)
                batches.setdefault(sig, []).append((reg, train_df, x_fut_df, prep["y"].to_numpy(dtype=float)))

            for _sig, items in batches.items():
                batch_train = pd.concat([it[1] for it in items], ignore_index=True)
                batch_fut = pd.concat([it[2] for it in items], ignore_index=True)
                fallback_map = {it[0]: it[3] for it in items}
                fc_lookup: dict[tuple[str, pd.Timestamp], pd.Series] = {}

                try:
                    sf = StatsForecast(
                        models=[AutoARIMA(season_length=1, stepwise=True, approximation=True)],
                        freq="W-SAT",
                        n_jobs=n_jobs if len(items) > 1 else 1,
                    )
                    fc = sf.forecast(df=batch_train, h=max_h, X_df=batch_fut, level=SF_LEVELS)
                    for _, r in fc.iterrows():
                        fc_lookup[(str(r["unique_id"]), pd.Timestamp(r["ds"]))] = r
                except Exception:  # noqa: BLE001
                    for reg, t_df, x_df, _ in items:
                        try:
                            sf_one = StatsForecast(
                                models=[AutoARIMA(season_length=1, stepwise=True, approximation=True)],
                                freq="W-SAT",
                                n_jobs=1,
                            )
                            fc_one = sf_one.forecast(df=t_df, h=max_h, X_df=x_df, level=SF_LEVELS)
                            for _, r in fc_one.iterrows():
                                fc_lookup[(str(r["unique_id"]), pd.Timestamp(r["ds"]))] = r
                        except Exception:  # noqa: BLE001
                            n_fallbacks += 1

                for reg, y_hist in fallback_map.items():
                    for h in horizon_list:
                        t_date = orig_ts + pd.Timedelta(days=7 * h)
                        row_s = fc_lookup.get((reg, t_date))
                        if row_s is not None:
                            q = _extract_sf_deciles(row_s, "AutoARIMA", is_rate_target)
                        else:
                            q = _fallback_persistence_deciles(y_hist, h, is_rate_target)
                        rec = {"region": reg, "origin_date": orig_ts, "horizon": h}
                        for j, col in enumerate(DECILE_COLS):
                            rec[col] = float(q[j])
                        pred_rows.append(rec)

    if n_fallbacks > 0:
        print(f"    [ARIMAX/{covariate_set}] Used persistence fallback on {n_fallbacks} degenerate region-origins.")

    preds = pd.DataFrame(pred_rows)
    targets = extract_evaluation_targets(panel_df, origins_df["origin_date"], target_col, horizons=horizon_list)
    merged = preds.merge(targets[["region", "origin_date", "horizon", "y_true"]], on=["region", "origin_date", "horizon"], how="left")
    return finalize_predictions_df(
        merged,
        model="harmonic_arimax",
        tier=tier,
        covariate_set=covariate_set,
        is_rate_target=is_rate_target,
    )
