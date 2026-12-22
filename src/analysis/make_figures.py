"""Phase 7 publication figure and table generator for respi-tsfm-bench.

Reads verified Phase 3–6 outputs (prediction Parquets, Gate 4 leaderboards,
ACI summaries, backfill stress-test summary, paired statistical tests,
clinical error dossier, and TSFM runtime metrics) and generates:

Figures (300 DPI PNG + vector PDF in results/figures/):
  1. fig1_us_leaderboard.{pdf,png}
  2. fig2_turning_points_and_equity.{pdf,png}
  3. fig3_aci_calibration.{pdf,png}
  4. fig4_scarcity_and_backfill.{pdf,png}
  5. fig5_armenia_transfer_and_errors.{pdf,png}

Tables (Markdown + LaTeX in results/tables/ + consolidated manuscript/tables_latex.tex):
  - table1_us_leaderboard.{md,tex}
  - table2_tier2_and_deployment.{md,tex}
  - tier1_us_by_phase_summary.csv
  - tier1_us_by_quartile_summary.csv
  - manuscript/tables_latex.tex

Strict scientific rules:
  - Never pool Tier 1 (US admissions) and Tier 2 (WHO SARI/ILI/Positivity).
  - Never pool SARI, ILI, and FluNet positivity together.
  - Never pool Retrospective (2023–2026) and Post-Release Prospective (Oct–Dec 2026).
  - Colorblind-safe Okabe–Ito palette and Viridis/Cividis heatmaps.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.eval.metrics import DECILE_COLS, decile_wis
from src.eval.phases import (
    PHASE_BASELINE,
    PHASE_DECLINE,
    PHASE_ONSET,
    PHASE_PEAK,
    label_epidemic_phases,
)
from src.eval.splits import PRIMARY_HORIZONS, get_rolling_origins
from src.models.common import (
    DEFAULT_PREDICTIONS_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    checkpoint_path,
    compute_region_scales,
)

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MANUSCRIPT_DIR = REPO_ROOT / "manuscript"

# Okabe–Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_GRAY = "#5C636A"
OI_BLACK = "#1F2328"
OI_YELLOW = "#F0E442"

COV_COLORS = {
    "univariate": OI_SKY,
    "env_holiday": OI_GREEN,
    "env_holiday_ed": OI_BLUE,
    "reference": OI_VERMILION,
}
COV_LABELS = {
    "univariate": "Univariate",
    "env_holiday": "+Env/Holiday",
    "env_holiday_ed": "+Env/Holiday+ED",
    "reference": "CDC Reference Ensemble",
}

MODEL_SHORT = {
    "timesfm_3p0": "TimesFM 3.0",
    "timesfm_2p5": "TimesFM 2.5",
    "chronos_2": "Chronos-2",
    "lgbm_quantile": "LightGBM",
    "harmonic_arimax": "Harm. ARIMAX",
    "autoets": "AutoETS",
    "flusight_ensemble": "CDC FluSight Ens.",
    "flat_persistence": "Flat Persistence",
    "seasonal_naive_52w": "Seasonal Naive 52w",
}

STATS_KEY_MAP = {
    ("timesfm_3p0", "env_holiday_ed"): "timesfm3_ed",
    ("timesfm_3p0", "env_holiday"): "timesfm3_env",
    ("timesfm_3p0", "univariate"): "timesfm3_uni",
    ("timesfm_2p5", "univariate"): "timesfm25_uni",
    ("chronos_2", "univariate"): "chronos2_uni",
    ("chronos_2", "env_holiday_ed"): "chronos2_ed",
    ("harmonic_arimax", "univariate"): "arimax_uni",
    ("harmonic_arimax", "env_holiday_ed"): "arimax_ed",
    ("lgbm_quantile", "env_holiday_ed"): "lgbm_ed",
    ("lgbm_quantile", "univariate"): "lgbm_uni",
    ("flusight_ensemble", "reference"): "flusight_ens",
    ("autoets", "univariate"): "autoets_uni",
    ("seasonal_naive_52w", "univariate"): "snaive_52w",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "figure.titlesize": 11.2,
            "figure.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
            "grid.color": "#D9DEE3",
            "grid.linewidth": 0.5,
            "grid.linestyle": "--",
        }
    )


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tex_escape(text: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "±": r"$\pm$",
        "−": r"-",
        "–": r"--",
        "—": r"---",
        "µ": r"$\mu$",
        "†": r"$\dagger$",
        "≈": r"$\approx$",
        "→": r"$\rightarrow$",
        "≤": r"$\le$",
        "≥": r"$\ge$",
    }
    s = str(text)
    for k, v in rep.items():
        s = s.replace(k, v)
    return s


def display_label(model: str, cov: str) -> str:
    m = MODEL_SHORT.get(model, model)
    if model == "flusight_ensemble":
        return m
    if cov == "univariate":
        return f"{m} (Univ)"
    if cov == "env_holiday":
        return f"{m} (+Env)"
    if cov == "env_holiday_ed":
        return f"{m} (+Env+ED)"
    return f"{m} ({cov})"


def sig_marker_vs_tfm3_ed(stats_df: pd.DataFrame, split: str, hg: str, model: str, cov: str) -> str:
    """Return BH-FDR marker vs timesfm_3p0 (env_holiday_ed): * DM q<0.05, † Wilcoxon q<0.05."""
    key = STATS_KEY_MAP.get((model, cov))
    if key is None or key == "timesfm3_ed":
        return ""
    sub = stats_df.loc[
        (stats_df["split"] == split)
        & (stats_df["horizon_group"] == hg)
        & (stats_df["model_a"] == "timesfm3_ed")
        & (stats_df["model_b"] == key)
    ]
    if sub.empty:
        return ""
    row = sub.iloc[0]
    mark = ""
    if bool(row.get("dm_sig_05", False)):
        mark += "*"
    if bool(row.get("wilcoxon_sig_05", False)):
        mark += "†"
    return mark


def _fmt_num(val: float | None, ndigits: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{val:.{ndigits}f}"


def _fmt_pct(val: float | None, ndigits: int = 1) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{100.0 * val:.{ndigits}f}%"


def _fmt_pct_tex(val: float | None, ndigits: int = 1) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{100.0 * val:.{ndigits}f}\\%"


def build_table1_and_fig1(lb: pd.DataFrame, stats_us: pd.DataFrame) -> str:
    us = lb.loc[
        (lb["tier"] == "tier1_us")
        & (lb["scope"] == "50_states_DC")
        & (lb["history"] == "full")
    ].copy()

    def _lookup(split: str, origin_set: str, hg: str) -> pd.DataFrame:
        return (
            us.loc[
                (us["split"] == split)
                & (us["origin_set"] == origin_set)
                & (us["horizon_group"] == hg)
            ]
            .set_index(["model", "covariate_set"])
        )

    r14_all = _lookup("retrospective", "all", "h1_4")
    r14_fs = _lookup("retrospective", "flusight_matched", "h1_4")
    r58_all = _lookup("retrospective", "all", "h5_8")
    p14_all = _lookup("prospective", "all", "h1_4")

    # US National footnote metrics
    nat_r14 = lb.loc[
        (lb["tier"] == "tier1_us")
        & (lb["scope"] == "US_national")
        & (lb["split"] == "retrospective")
        & (lb["horizon_group"] == "h1_4")
        & (lb["history"] == "full")
    ].set_index(["model", "covariate_set"])
    nat_tfm3 = float(nat_r14.loc[("timesfm_3p0", "env_holiday_ed"), "wis"])
    nat_fs = float(nat_r14.loc[("flusight_ensemble", "reference"), "wis"])
    nat_rel = 100.0 * (nat_tfm3 - nat_fs) / nat_fs

    # Order models by Retrospective h1_4 FluSight-matched WIS
    ordered_keys = list(r14_fs.sort_values("wis").index)

    rows = []
    for model, cov in ordered_keys:
        mk_r14 = sig_marker_vs_tfm3_ed(stats_us, "retrospective", "h1_4", model, cov)
        mk_r58 = sig_marker_vs_tfm3_ed(stats_us, "retrospective", "h5_8", model, cov)
        mk_p14 = sig_marker_vs_tfm3_ed(stats_us, "prospective", "h1_4", model, cov)

        def _get(df: pd.DataFrame, col: str) -> float | None:
            if (model, cov) not in df.index:
                return None
            return float(df.loc[(model, cov), col])

        rows.append(
            {
                "model": model,
                "covariate_set": cov,
                "model_name": MODEL_SHORT.get(model, model),
                "cov_label": COV_LABELS.get(cov, cov),
                "r14_all_wis": _get(r14_all, "wis") if model != "flusight_ensemble" else None,
                "r14_all_mase": _get(r14_all, "mase") if model != "flusight_ensemble" else None,
                "r14_all_cov80": _get(r14_all, "cov_80") if model != "flusight_ensemble" else None,
                "r14_fs_wis": _get(r14_fs, "wis"),
                "r14_fs_mase": _get(r14_fs, "mase"),
                "r14_fs_cov80": _get(r14_fs, "cov_80"),
                "r14_mark": mk_r14,
                "r58_wis": _get(r58_all, "wis") if model != "flusight_ensemble" else None,
                "r58_cov80": _get(r58_all, "cov_80") if model != "flusight_ensemble" else None,
                "r58_mark": mk_r58,
                "p14_wis": _get(p14_all, "wis"),
                "p14_mase": _get(p14_all, "mase"),
                "p14_cov80": _get(p14_all, "cov_80"),
                "p14_mark": mk_p14,
            }
        )

    # Markdown Table 1
    md_lines = [
        "# Table 1. Tier 1 US Influenza Hospital Admissions (50 States + DC): Retrospective vs. Post-Release Prospective Leaderboard",
        "",
        "Full training history (`history=full`). Strictly separates Retrospective (2023–2026: 101 weekly origins, 85 FluSight-matched) from post-release Prospective holdout (Oct–Dec 2026, after TimesFM 3.0's Aug 31, 2026 release: 11 weekly origins of which 10 had realized outcomes, `n=1,734`).",
        "",
        "| Model | Covariate Tier | Retro h=1–4 All-101 WIS (MASE, Cov80) | Retro h=1–4 FS-85 WIS (MASE, Cov80) | Retro h=5–8 All-101 WIS (Cov80) | Prosp. h=1–4 WIS (MASE, Cov80) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        c_all = (
            f"{_fmt_num(r['r14_all_wis'])}{r['r14_mark']} ({_fmt_num(r['r14_all_mase'], 3)}, {_fmt_pct(r['r14_all_cov80'])})"
            if r["r14_all_wis"] is not None
            else "-- (85 origins only)"
        )
        c_fs_mark = r["r14_mark"] if r["model"] == "flusight_ensemble" else ""
        c_fs = f"{_fmt_num(r['r14_fs_wis'])}{c_fs_mark} ({_fmt_num(r['r14_fs_mase'], 3)}, {_fmt_pct(r['r14_fs_cov80'])})"
        c_r58 = (
            f"{_fmt_num(r['r58_wis'])}{r['r58_mark']} ({_fmt_pct(r['r58_cov80'])})"
            if r["r58_wis"] is not None
            else "--"
        )
        c_p14 = f"{_fmt_num(r['p14_wis'])}{r['p14_mark']} ({_fmt_num(r['p14_mase'], 3)}, {_fmt_pct(r['p14_cov80'])})"
        md_lines.append(f"| {r['model_name']} | {r['cov_label']} | {c_all} | {c_fs} | {c_r58} | {c_p14} |")

    md_lines.extend(
        [
            "",
            "*Significance markers* (paired two-sided tests vs. `TimesFM 3.0 (+Env+ED)` with step-up Benjamini–Hochberg FDR correction within split × horizon family): `*` DM HAC `q < 0.05`; `†` Wilcoxon signed-rank `q < 0.05`. Retrospective `h=1–4` markers appear on `All-101` for the 7 tested non-FluSight models and on `FS-85` for `CDC FluSight Ens.` (Fig 1A displays the same retrospective `h=1–4` family markers alongside FS-85 bars). Note: in the early-season Prospective holdout (`Oct–Dec 2026`), `CDC FluSight Ensemble` significantly outperformed `TimesFM 3.0 (+Env+ED)` (44.73 vs. 55.67; DM `q = 0.030`, Wilcoxon `q = 0.013`).",
            "",
            f"*US National aggregate (separate scale, n=404 retrospective h=1–4 origins)*: `TimesFM 3.0 (+Env+ED)` WIS = **{nat_tfm3:,.1f}** vs. `CDC FluSight Ensemble` WIS = **{nat_fs:,.1f}** (**{nat_rel:+.1f}%**, `n=340` FluSight-matched).",
            "",
        ]
    )
    (TABLES_DIR / "table1_us_leaderboard.md").write_text("\n".join(md_lines), encoding="utf-8")

    # LaTeX Table 1
    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Tier 1 US influenza hospital admissions leaderboard (50 states + DC, full history), strictly separating Retrospective (2023--2026) and post-release Prospective (Oct--Dec 2026) splits.}",
        r"\label{tab:tier1_us_leaderboard}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & Covariate Tier & Retro $h$=1--4 All-101 & Retro $h$=1--4 FS-85 & Retro $h$=5--8 All-101 & Prosp.\ $h$=1--4 (Oct--Dec 2026) \\",
        r" & & WIS (MASE, Cov80) & WIS (MASE, Cov80) & WIS (Cov80) & WIS (MASE, Cov80) \\",
        r"\midrule",
    ]
    for r in rows:
        mk_r14 = r["r14_mark"].replace("†", r"$\dagger$")
        mk_r58 = r["r58_mark"].replace("†", r"$\dagger$")
        mk_p14 = r["p14_mark"].replace("†", r"$\dagger$")
        c_all = (
            f"{_fmt_num(r['r14_all_wis'])}{mk_r14} ({_fmt_num(r['r14_all_mase'], 3)}, {_fmt_pct_tex(r['r14_all_cov80'])})"
            if r["r14_all_wis"] is not None
            else "--"
        )
        c_fs_mark = mk_r14 if r["model"] == "flusight_ensemble" else ""
        c_fs = f"{_fmt_num(r['r14_fs_wis'])}{c_fs_mark} ({_fmt_num(r['r14_fs_mase'], 3)}, {_fmt_pct_tex(r['r14_fs_cov80'])})"
        c_r58 = (
            f"{_fmt_num(r['r58_wis'])}{mk_r58} ({_fmt_pct_tex(r['r58_cov80'])})"
            if r["r58_wis"] is not None
            else "--"
        )
        c_p14 = f"{_fmt_num(r['p14_wis'])}{mk_p14} ({_fmt_num(r['p14_mase'], 3)}, {_fmt_pct_tex(r['p14_cov80'])})"
        tex_lines.append(
            f"{tex_escape(r['model_name'])} & {tex_escape(r['cov_label'])} & {c_all} & {c_fs} & {c_r58} & {c_p14} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{2pt}",
            r"\begin{minipage}{0.98\textwidth}\scriptsize",
            r"\textit{Notes:} Lower WIS and MASE are better; nominal Cov80 is 80.0\%. FS-85 denotes the exact 85 retrospective weekly origins matched to CDC FluSight Ensemble ($n=17{,}334$ state-week-horizon observations); All-101 has $n=20{,}576$ ($h$=1--4) and $n=20{,}556$ ($h$=5--8); Prospective has 11 weekly origins of which 10 had realized outcomes ($n=1{,}734$). Significance markers compare against TimesFM~3.0 (+Env+ED) with step-up BH-FDR within each split $\times$ horizon family: $^*$HAC DM $q<0.05$; $^{\dagger}$Wilcoxon $q<0.05$. Retrospective $h$=1--4 markers are placed on All-101 for the 7 tested non-FluSight models and on FS-85 for CDC FluSight Ens.\ (Fig~1A displays the same retrospective $h$=1--4 family markers alongside FS-85 bars). Separate US National aggregate (retrospective $h$=1--4): TimesFM~3.0 (+Env+ED) WIS = 2,614.1 ($n=404$) vs.\ CDC FluSight Ensemble WIS = 3,278.8 ($n=340$, $-20.3\%$).",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_str = "\n".join(tex_lines)
    (TABLES_DIR / "table1_us_leaderboard.tex").write_text(tex_str + "\n", encoding="utf-8")

    # --- Fig 1: 3-panel horizontal Cleveland bar/dot chart ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.2), sharey=True)
    y_pos = np.arange(len(ordered_keys))[::-1]
    labels = [display_label(m, c) for m, c in ordered_keys]
    colors = [COV_COLORS.get(c, OI_GRAY) for _, c in ordered_keys]

    panels = [
        (
            axes[0],
            r14_fs,
            "retrospective",
            "h1_4",
            "A. Retrospective h=1–4\n(FS-85 matched, n=17,334)",
            float(r14_fs.loc[("flusight_ensemble", "reference"), "wis"]),
            "CDC FluSight Ens. (77.34)",
            205.0,
        ),
        (
            axes[1],
            r58_all,
            "retrospective",
            "h5_8",
            "B. Retrospective h=5–8\n(All 101 origins, n=20,556)",
            None,
            None,
            215.0,
        ),
        (
            axes[2],
            p14_all,
            "prospective",
            "h1_4",
            "C. Post-Release Prospective h=1–4\n(Oct–Dec 2026, n=1,734)",
            float(p14_all.loc[("flusight_ensemble", "reference"), "wis"]),
            "CDC FluSight Ens. (44.73)",
            200.0,
        ),
    ]

    for ax, df_p, split_name, hg_name, title, ref_val, ref_lbl, xmax in panels:
        vals = []
        marks = []
        for m, c in ordered_keys:
            if (m, c) in df_p.index and not (hg_name == "h5_8" and m == "flusight_ensemble"):
                vals.append(float(df_p.loc[(m, c), "wis"]))
            else:
                vals.append(np.nan)
            marks.append(sig_marker_vs_tfm3_ed(stats_us, split_name, hg_name, m, c))

        for y, val, col, mk in zip(y_pos, vals, colors, marks):
            if np.isfinite(val):
                draw_val = min(val, xmax - 18.0)
                ax.barh(y, draw_val, height=0.66, color=col, alpha=0.88, edgecolor="white", linewidth=0.5, zorder=2)
                if val > xmax - 18.0:
                    ax.text(
                        draw_val - 2.0,
                        y,
                        f"{val:.1f} →{mk}",
                        va="center",
                        ha="right",
                        fontsize=6.8,
                        fontweight="bold",
                        color="white",
                        zorder=4,
                    )
                else:
                    ax.text(
                        draw_val + 2.5,
                        y,
                        f"{val:.1f}{mk}",
                        va="center",
                        ha="left",
                        fontsize=6.9,
                        color=OI_BLACK,
                        zorder=4,
                    )
            else:
                ax.text(4.0, y, "N/A (h=1–4 only)", va="center", ha="left", fontsize=6.5, color=OI_GRAY, style="italic")

        if ref_val is not None:
            ax.axvline(ref_val, color=OI_VERMILION, linestyle="--", linewidth=1.2, zorder=3)
            ax.text(
                ref_val + 2.5,
                len(ordered_keys) - 0.55,
                ref_lbl,
                fontsize=6.6,
                color=OI_VERMILION,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.7, len(ordered_keys) + 0.1)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Mean Decile-WIS (lower is better)")
        ax.grid(axis="x", zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.6)

    legend_handles = [
        Patch(facecolor=COV_COLORS[k], label=COV_LABELS[k], alpha=0.88)
        for k in ("env_holiday_ed", "env_holiday", "univariate", "reference")
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.995),
        ncol=4,
        frameon=False,
        fontsize=8.0,
    )
    fig.suptitle("Tier 1 US Influenza Hospitalizations (50 States + DC): Overall & Post-Release Forecast Accuracy", y=1.05)
    fig.text(
        0.56,
        -0.015,
        "Significance vs. TimesFM 3.0 (+Env+ED), BH-FDR adjusted within split × horizon family: * HAC DM q < 0.05; † Wilcoxon q < 0.05.",
        ha="center",
        fontsize=7.3,
        color=OI_GRAY,
    )
    fig.subplots_adjust(wspace=0.08, top=0.84, bottom=0.11, left=0.18, right=0.98)
    save_fig(fig, "fig1_us_leaderboard")
    return tex_str


def build_fig2_turning_points_and_equity(stats_phase: pd.DataFrame) -> None:
    us_panel = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    meta = pd.read_csv(REPO_ROOT / "configs" / "us_state_metadata.csv")
    ens_ref = pd.read_parquet(PROCESSED_DIR / "flusight_ensemble_reference.parquet")

    us_orig = get_rolling_origins(us_panel, split="all", flusight_ensemble_df=ens_ref)
    retro_origins = set(pd.to_datetime(us_orig.loc[us_orig["split"] == "retrospective", "origin_date"]))
    fs_origins = set(pd.to_datetime(us_orig.loc[us_orig["is_flusight_origin"], "origin_date"]))

    # Evaluation-only phase labels & per-region seasonal naive scales
    phases_df = label_epidemic_phases(us_panel, "admissions")[["region", "week_end", "epi_phase"]].rename(
        columns={"week_end": "target_week_end"}
    )
    phases_df["target_week_end"] = pd.to_datetime(phases_df["target_week_end"])
    scales = compute_region_scales(us_panel, "admissions")
    q_map = dict(zip(meta["region"], meta["pop_quartile"]))

    selected = [
        ("timesfm_3p0", "env_holiday_ed"),
        ("timesfm_3p0", "univariate"),
        ("timesfm_2p5", "univariate"),
        ("flusight_ensemble", "reference"),
        ("chronos_2", "univariate"),
        ("chronos_2", "env_holiday_ed"),
        ("harmonic_arimax", "univariate"),
        ("lgbm_quantile", "env_holiday_ed"),
        ("flat_persistence", "univariate"),
        ("seasonal_naive_52w", "univariate"),
    ]

    phase_rows = []
    quart_rows = []
    for model, cov in selected:
        p = checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier="tier1_us", target_col="admissions", model=model, covariate_set=cov)
        df = pd.read_parquet(p)
        df["origin_date"] = pd.to_datetime(df["origin_date"])
        df["target_week_end"] = df["origin_date"] + pd.to_timedelta(7 * df["horizon"].astype(int), unit="D")
        df = df.loc[
            (df["region"] != "US")
            & df["horizon"].isin(PRIMARY_HORIZONS)
            & df["origin_date"].isin(retro_origins)
            & np.isfinite(df["y_true"])
        ].copy()
        q_arr = df[DECILE_COLS].to_numpy(dtype=np.float64)
        yt = df["y_true"].to_numpy(dtype=np.float64)
        df["wis"] = decile_wis(yt, q_arr)
        df["ae"] = np.abs(yt - df["q0.5"].to_numpy(dtype=np.float64))
        df["scale"] = df["region"].map(scales)
        df["mase_i"] = df["ae"] / df["scale"].replace(0.0, np.nan)
        df["pop_quartile"] = df["region"].map(q_map)
        df = df.merge(phases_df, on=["region", "target_week_end"], how="left")

        # Exact FS-85 matched subset for apples-to-apples phase comparison with CDC FluSight Ensemble
        df_fs = df.loc[df["origin_date"].isin(fs_origins)]
        for ph in (PHASE_BASELINE, PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE):
            sub = df_fs.loc[df_fs["epi_phase"] == ph]
            if not sub.empty:
                phase_rows.append(
                    {
                        "model": model,
                        "covariate_set": cov,
                        "label": display_label(model, cov),
                        "epi_phase": ph,
                        "n": int(len(sub)),
                        "wis": float(sub["wis"].mean()),
                        "mase": float(sub["mase_i"].mean()),
                    }
                )

        # Population quartile equity (all 101 origins, excluding FluSight which uses FS-85)
        q_src = df_fs if model == "flusight_ensemble" else df
        for pq in ("Q1", "Q2", "Q3", "Q4"):
            sub = q_src.loc[q_src["pop_quartile"] == pq]
            if not sub.empty:
                quart_rows.append(
                    {
                        "model": model,
                        "covariate_set": cov,
                        "label": display_label(model, cov),
                        "pop_quartile": pq,
                        "origin_set": "flusight_matched" if model == "flusight_ensemble" else "all_101",
                        "n": int(len(sub)),
                        "wis": float(sub["wis"].mean()),
                        "mase": float(sub["mase_i"].mean()),
                    }
                )

    df_ph = pd.DataFrame(phase_rows)
    df_qt = pd.DataFrame(quart_rows)
    df_ph.to_csv(TABLES_DIR / "tier1_us_by_phase_summary.csv", index=False)
    df_qt.to_csv(TABLES_DIR / "tier1_us_by_quartile_summary.csv", index=False)

    # Verify exact match with stats_tier1_us_by_phase.csv for TimesFM 3.0 (+Env+ED) vs FluSight
    for ph in (PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE):
        chk_fig = float(
            df_ph.loc[
                (df_ph["model"] == "timesfm_3p0") & (df_ph["covariate_set"] == "env_holiday_ed") & (df_ph["epi_phase"] == ph),
                "wis",
            ].iloc[0]
        )
        chk_st = float(
            stats_phase.loc[
                (stats_phase["model_a"] == "timesfm3_ed")
                & (stats_phase["model_b"] == "flusight_ens")
                & (stats_phase["epi_phase"] == ph),
                "wis_a",
            ].iloc[0]
        )
        assert abs(chk_fig - chk_st) < 1e-6, f"Phase WIS mismatch on {ph}: {chk_fig} vs {chk_st}"

    # --- Plot Fig 2: 2-panel heatmaps ---
    model_order = [display_label(m, c) for m, c in selected]
    ph_order = [PHASE_BASELINE, PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE]
    ph_titles = [
        "Inter-epidemic\nBaseline\n(n=8,289)",
        "Onset\nAcceleration\n(n=1,549)",
        "Peak Window\n(±2 wks)\n(n=2,914)",
        "Post-Peak\nDecline\n(n=4,582)",
    ]
    piv_ph_wis = df_ph.pivot(index="label", columns="epi_phase", values="wis").reindex(index=model_order, columns=ph_order)
    # Normalize each column relative to CDC FluSight Ensemble for color contrast (1.0 = FluSight parity)
    fs_lbl = display_label("flusight_ensemble", "reference")
    rel_ph = piv_ph_wis.div(piv_ph_wis.loc[fs_lbl], axis=1)

    q_order = ["Q1", "Q2", "Q3", "Q4"]
    q_titles = ["Q1\n(Rural / Small,\n0.6–1.8M)", "Q2\n(2.0–4.6M)", "Q3\n(4.6–7.6M)", "Q4\n(Urban / Large,\n7.7–39.5M)"]
    piv_qt_mase = df_qt.pivot(index="label", columns="pop_quartile", values="mase").reindex(index=model_order, columns=q_order)
    piv_qt_wis = df_qt.pivot(index="label", columns="pop_quartile", values="wis").reindex(index=model_order, columns=q_order)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.7), sharey=True)

    im1 = ax1.imshow(rel_ph.to_numpy(), cmap="viridis_r", aspect="auto", vmin=0.68, vmax=1.55)
    for i in range(len(model_order)):
        for j, ph in enumerate(ph_order):
            val = piv_ph_wis.iloc[i, j]
            rel = rel_ph.iloc[i, j]
            is_best = np.isclose(val, piv_ph_wis.iloc[:, j].min())
            txt = f"{val:.1f}\n({rel:.2f}×)"
            if is_best:
                txt = f"★ {val:.1f}\n({rel:.2f}×)"
            color_txt = "white" if rel > 1.08 else OI_BLACK
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.7, fontweight="bold" if is_best else "normal", color=color_txt)

    ax1.set_xticks(np.arange(len(ph_order)))
    ax1.set_xticklabels(ph_titles, fontsize=7.6)
    ax1.set_yticks(np.arange(len(model_order)))
    ax1.set_yticklabels(model_order, fontsize=7.8)
    ax1.set_title("A. Turning-Point Complementarity (FS-85 Matched)\nWIS & Ratio vs. CDC FluSight Ensemble", pad=10)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02)
    cbar1.set_label("WIS / FluSight WIS (<1 beats FluSight)", fontsize=7.6)

    im2 = ax2.imshow(piv_qt_mase.to_numpy(), cmap="cividis_r", aspect="auto", vmin=0.75, vmax=1.65)
    for i in range(len(model_order)):
        for j in range(len(q_order)):
            mase_v = piv_qt_mase.iloc[i, j]
            wis_v = piv_qt_wis.iloc[i, j]
            is_best = np.isclose(mase_v, piv_qt_mase.iloc[:, j].min())
            txt = f"{mase_v:.2f}\n(WIS {wis_v:.0f})"
            if is_best:
                txt = f"★ {mase_v:.2f}\n(WIS {wis_v:.0f})"
            color_txt = "white" if mase_v > 1.22 else OI_BLACK
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.7, fontweight="bold" if is_best else "normal", color=color_txt)

    ax2.set_xticks(np.arange(len(q_order)))
    ax2.set_xticklabels(q_titles, fontsize=7.5)
    ax2.set_title("B. Population-Quartile Equity (Retrospective h=1–4)\nScale-Free MASE (Mean WIS in Parentheses)", pad=10)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02)
    cbar2.set_label("MASE (lower is better; <1 beats Seasonal Naive)", fontsize=7.6)

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#CCCCCC")
            spine.set_linewidth(0.6)

    fig.suptitle("Epidemic Phase Turning-Point Complementarity & Population-Size Equity (Tier 1 US, 2023–2026)", y=1.02)
    fig.text(
        0.53,
        -0.02,
        "★ denotes lowest error in column. Onset & Peak ±2w: TimesFM 3.0 (+Env+ED) significantly beats FluSight (DM q = 0.038, 0.045); Post-Peak Decline: FluSight beats TimesFM 3.0 (Wilcoxon q = 0.008). CDC FluSight row in Panel B uses FS-85 origins.",
        ha="center",
        fontsize=7.2,
        color=OI_GRAY,
    )
    fig.subplots_adjust(wspace=0.18, top=0.84, bottom=0.14, left=0.17, right=0.96)
    save_fig(fig, "fig2_turning_points_and_equity")


def build_fig3_aci_calibration() -> None:
    ov = pd.read_csv(RESULTS_DIR / "aci_summary_overall.csv")
    ph = pd.read_csv(RESULTS_DIR / "aci_summary_by_phase.csv")
    qt = pd.read_csv(RESULTS_DIR / "aci_summary_by_quartile.csv")

    models = [
        ("lgbm_quantile", "env_holiday_ed", "LightGBM\n(+Env+ED)", OI_ORANGE),
        ("timesfm_3p0", "env_holiday_ed", "TimesFM 3.0\n(+Env+ED)", OI_BLUE),
        ("chronos_2", "univariate", "Chronos-2\n(Univ)", OI_GREEN),
    ]

    fig = plt.figure(figsize=(13.0, 5.4))
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22, figure=fig)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Panel A: 80% empirical coverage before vs after per-region ACI across Overall & Phases
    cats = ["Overall", "Onset\nAccel.", "Peak\n±2 wks", "Post-Peak\nDecline"]
    cat_keys = [None, PHASE_ONSET, PHASE_PEAK, PHASE_DECLINE]
    x_base = np.arange(len(cats))
    offsets = [-0.26, 0.0, 0.26]

    for (m, c, m_lbl, col), off in zip(models, offsets):
        raw80, aci80 = [], []
        for ck in cat_keys:
            if ck is None:
                row = ov.loc[
                    (ov["tier"] == "tier1_us")
                    & (ov["split"] == "retrospective")
                    & (ov["horizon_group"] == "h1_4")
                    & (ov["aci_group"] == "region")
                    & (ov["model"] == m)
                    & (ov["covariate_set"] == c)
                ].iloc[0]
            else:
                row = ph.loc[
                    (ph["tier"] == "tier1_us")
                    & (ph["aci_group"] == "region")
                    & (ph["model"] == m)
                    & (ph["covariate_set"] == c)
                    & (ph["epi_phase"] == ck)
                ].iloc[0]
            raw80.append(100.0 * float(row["raw_cov80"]))
            aci80.append(100.0 * float(row["aci_cov80"]))

        xs = x_base + off
        for i in range(len(cats)):
            ax1.plot([xs[i], xs[i]], [raw80[i], aci80[i]], color=col, linewidth=2.0, alpha=0.85, zorder=2)
        ax1.scatter(xs, raw80, s=48, facecolors="white", edgecolors=col, linewidths=1.7, zorder=3, label=f"{m_lbl.replace(chr(10), ' ')} (Raw)")
        ax1.scatter(xs, aci80, s=56, color=col, zorder=4, label=f"{m_lbl.replace(chr(10), ' ')} (Per-Region ACI)")

        # Key annotations for LightGBM Peak & Overall
        if m == "lgbm_quantile":
            ax1.text(xs[0] - 0.02, raw80[0] - 3.6, f"{raw80[0]:.1f}%", ha="center", va="top", fontsize=6.4, color=OI_VERMILION)
            ax1.text(xs[0] - 0.02, aci80[0] + 2.6, f"{aci80[0]:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=OI_BLACK)
            ax1.text(xs[2] - 0.02, raw80[2] - 3.6, f"{raw80[2]:.1f}%", ha="center", va="top", fontsize=6.4, color=OI_VERMILION)
            ax1.text(xs[2] - 0.02, aci80[2] + 2.6, f"{aci80[2]:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=OI_BLACK)

    ax1.axhline(80.0, color=OI_BLACK, linestyle="--", linewidth=1.1, zorder=1)
    ax1.text(3.43, 81.2, "Nominal 80%", ha="right", va="bottom", fontsize=7.0, color=OI_BLACK, fontweight="bold")
    ax1.set_xticks(x_base)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylim(18, 100)
    ax1.set_ylabel("80% Prediction Interval Empirical Coverage (%)")
    ax1.set_title("A. Coverage Repair: Raw vs. Per-Region ACI\n(Tier 1 US, Retrospective h=1–4)", pad=10)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=6.5,
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )

    # Panel B: Q1–Q4 95% Interval Width comparing Raw, Per-Region ACI, and Rescaled Pop-Quartile ACI
    focus_models = [
        ("timesfm_3p0", "env_holiday_ed", "TimesFM 3.0 (+Env+ED)"),
        ("lgbm_quantile", "env_holiday_ed", "LightGBM (+Env+ED)"),
    ]
    x_q = np.arange(4)
    w = 0.13
    configs = [
        ("timesfm_3p0", "region", "raw_w95", "raw_cov95", "TFM3 Raw", "#A6CEE3", "//"),
        ("timesfm_3p0", "region", "aci_w95", "aci_cov95", "TFM3 Region ACI", OI_BLUE, ""),
        ("timesfm_3p0", "pop_quartile", "aci_w95", "aci_cov95", "TFM3 Quartile ACI", OI_GREEN, ""),
        ("lgbm_quantile", "region", "raw_w95", "raw_cov95", "LGBM Raw", "#FDBF6F", "//"),
        ("lgbm_quantile", "region", "aci_w95", "aci_cov95", "LGBM Region ACI", OI_ORANGE, ""),
        ("lgbm_quantile", "pop_quartile", "aci_w95", "aci_cov95", "LGBM Quartile ACI", OI_VERMILION, ""),
    ]
    pos_offsets = np.linspace(-2.5 * w, 2.5 * w, 6)

    for (m, grp, wcol, ccol, lbl, col, hatch), off in zip(configs, pos_offsets):
        sub = qt.loc[
            (qt["tier"] == "tier1_us")
            & (qt["model"] == m)
            & (qt["covariate_set"] == "env_holiday_ed")
            & (qt["aci_group"] == grp)
        ].set_index("pop_quartile")
        vals = [float(sub.loc[q, wcol]) for q in ("Q1", "Q2", "Q3", "Q4")]
        ax2.bar(x_q + off, vals, width=w, color=col, hatch=hatch, edgecolor="white", linewidth=0.4, label=lbl, zorder=2)

    # Annotate exact Q4 95% width reductions (region -> rescaled pop_quartile)
    t_reg_q4 = qt.loc[(qt["model"] == "timesfm_3p0") & (qt["covariate_set"] == "env_holiday_ed") & (qt["aci_group"] == "region") & (qt["pop_quartile"] == "Q4")].iloc[0]
    t_pq_q4 = qt.loc[(qt["model"] == "timesfm_3p0") & (qt["covariate_set"] == "env_holiday_ed") & (qt["aci_group"] == "pop_quartile") & (qt["pop_quartile"] == "Q4")].iloc[0]
    l_reg_q4 = qt.loc[(qt["model"] == "lgbm_quantile") & (qt["covariate_set"] == "env_holiday_ed") & (qt["aci_group"] == "region") & (qt["pop_quartile"] == "Q4")].iloc[0]
    l_pq_q4 = qt.loc[(qt["model"] == "lgbm_quantile") & (qt["covariate_set"] == "env_holiday_ed") & (qt["aci_group"] == "pop_quartile") & (qt["pop_quartile"] == "Q4")].iloc[0]
    t_pct = 100.0 * (t_pq_q4["aci_w95"] - t_reg_q4["aci_w95"]) / t_reg_q4["aci_w95"]
    l_pct = 100.0 * (l_pq_q4["aci_w95"] - l_reg_q4["aci_w95"]) / l_reg_q4["aci_w95"]

    ax2.annotate(
        f"Q4 95% width cut:\nTFM3: {t_pct:.1f}% (Cov95 {100*t_reg_q4['aci_cov95']:.1f}%→{100*t_pq_q4['aci_cov95']:.1f}%)\nLGBM: {l_pct:.1f}% (Cov95 {100*l_reg_q4['aci_cov95']:.1f}%→{100*l_pq_q4['aci_cov95']:.1f}%)",
        xy=(3.0, t_pq_q4["aci_w95"]),
        xytext=(0.12, 2450),
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BBBBBB", linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        zorder=5,
    )

    ax2.set_xticks(x_q)
    ax2.set_xticklabels(["Q1\n(Small/Rural)", "Q2", "Q3", "Q4\n(Large/Urban)"], fontsize=8.0)
    ax2.set_ylabel("Mean 95% Interval Width (Admissions)")
    ax2.set_ylim(0, 3300)
    ax2.set_title("B. 95% Interval Width by Population Quartile\n(Raw vs. Per-Region vs. Rescaled Quartile ACI)", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper left", fontsize=6.5, ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    fig.suptitle("Adaptive Conformal Inference (ACI) Calibration Reliability & Quartile Width Efficiency", y=1.02)
    fig.subplots_adjust(top=0.84, bottom=0.23, left=0.07, right=0.98)
    save_fig(fig, "fig3_aci_calibration")


def build_fig4_scarcity_and_backfill(lb: pd.DataFrame) -> None:
    bf = pd.read_csv(RESULTS_DIR / "backfill_penalty_summary.csv")
    us = lb.loc[
        (lb["tier"] == "tier1_us")
        & (lb["scope"] == "50_states_DC")
        & (lb["split"] == "retrospective")
        & (lb["origin_set"] == "all")
        & (lb["horizon_group"] == "h1_4")
    ].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1))

    # --- Panel A: Data-Scarcity Crossover Curve ---
    hist_order = ["26w", "52w", "104w", "full"]
    hist_labels = ["26 wks\n(0.5 yr)", "52 wks\n(1 yr)", "104 wks\n(2 yrs)", "Full\n(~3–4 yrs)"]
    x_h = np.arange(len(hist_order))

    lgbm_univ_sub = us.loc[(us["model"] == "lgbm_quantile") & (us["covariate_set"] == "univariate")].set_index("history")
    for cov, col, marker, lbl in [
        ("env_holiday_ed", OI_VERMILION, "o", "LightGBM (+Env+ED)"),
        ("univariate", OI_ORANGE, "s", "LightGBM (Univ)"),
    ]:
        sub = us.loc[(us["model"] == "lgbm_quantile") & (us["covariate_set"] == cov)].set_index("history")
        ys = [float(sub.loc[h, "wis"]) for h in hist_order]
        c80s = [100.0 * float(sub.loc[h, "cov_80"]) for h in hist_order]
        ax1.plot(x_h, ys, color=col, marker=marker, markersize=6.5, linewidth=2.0, label=lbl, zorder=4)
        if cov == "env_holiday_ed":
            for xi, h_name, yi, ci in zip(x_h, hist_order, ys, c80s):
                y_anchor = max(yi, float(lgbm_univ_sub.loc[h_name, "wis"]))
                y_off = 4.6 if h_name == "52w" else 2.6
                ax1.text(xi, y_anchor + y_off, f"{yi:.1f}\n(Cov80 {ci:.0f}%)", ha="center", va="bottom", fontsize=6.4, color=col, fontweight="bold")

    # Zero-shot horizontal reference lines
    refs = [
        ("chronos_2", "univariate", OI_GREEN, "--", "Chronos-2 (Univ): 75.4"),
        ("timesfm_2p5", "univariate", OI_PURPLE, "-.", "TimesFM 2.5 (Univ): 71.4"),
        ("timesfm_3p0", "univariate", OI_SKY, "--", "TimesFM 3.0 (Univ): 68.4"),
        ("timesfm_3p0", "env_holiday_ed", OI_BLUE, "-", "TimesFM 3.0 (+Env+ED): 64.1"),
    ]
    for m, c, col, ls, lbl in refs:
        val = float(us.loc[(us["model"] == m) & (us["covariate_set"] == c), "wis"].iloc[0])
        ax1.axhline(val, color=col, linestyle=ls, linewidth=1.4, label=lbl, zorder=2)

    ax1.set_xticks(x_h)
    ax1.set_xticklabels(hist_labels, fontsize=8.0)
    ax1.set_xlim(-0.38, 3.38)
    ax1.set_ylim(56, 122)
    ax1.set_ylabel("Mean Decile-WIS (lower is better)")
    ax1.set_xlabel("LightGBM Training History Window")
    ax1.set_title("A. Data-Scarcity Crossover Curve\n(Tier 1 US, Retro h=1–4, All 101 Origins)", pad=10)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    # --- Panel B: 3-Model Real-Time as_of Backfill Penalty (2025–2026) ---
    bf_models = [
        ("timesfm_3p0", "env_holiday_ed", "TimesFM 3.0\n(+Env+ED)"),
        ("chronos_2", "env_holiday_ed", "Chronos-2\n(+Env+ED)"),
        ("lgbm_quantile", "env_holiday_ed", "LightGBM\n(+Env+ED)"),
        ("lgbm_quantile", "univariate", "LightGBM\n(Univ)"),
    ]
    x_b = np.arange(len(bf_models))
    wb = 0.34
    h14_vals, h58_vals = [], []
    h14_abs, h58_abs = [], []
    for m, c, _ in bf_models:
        r14 = bf.loc[(bf["model"] == m) & (bf["covariate_set"] == c) & (bf["horizon_group"] == "h1_4")].iloc[0]
        r58 = bf.loc[(bf["model"] == m) & (bf["covariate_set"] == c) & (bf["horizon_group"] == "h5_8")].iloc[0]
        h14_vals.append(float(r14["penalty_pct"]))
        h58_vals.append(float(r58["penalty_pct"]))
        h14_abs.append(float(r14["backfill_penalty_wis"]))
        h58_abs.append(float(r58["backfill_penalty_wis"]))

    b1 = ax2.bar(x_b - wb / 2, h14_vals, width=wb, color=OI_BLUE, label="h=1–4 (Primary)", zorder=3)
    b2 = ax2.bar(x_b + wb / 2, h58_vals, width=wb, color=OI_ORANGE, label="h=5–8 (Secondary)", zorder=3)
    ax2.axhline(0.0, color=OI_BLACK, linewidth=0.9, zorder=2)

    for rect, pct, dabs in zip(b1, h14_vals, h14_abs):
        ax2.text(rect.get_x() + rect.get_width() / 2, pct - 0.18, f"{pct:.2f}%\n({dabs:+.2f})", ha="center", va="top", fontsize=6.5, color=OI_BLACK, fontweight="bold")
    for rect, pct, dabs in zip(b2, h58_vals, h58_abs):
        ax2.text(rect.get_x() + rect.get_width() / 2, pct - 0.18, f"{pct:.2f}%\n({dabs:+.2f})", ha="center", va="top", fontsize=6.5, color=OI_BLACK, fontweight="bold")

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([x[2] for x in bf_models], fontsize=7.8)
    ax2.set_ylim(-9.8, 0.8)
    ax2.set_ylabel("Backfill Penalty: (WIS_RT − WIS_Final) / WIS_Final (%)")
    ax2.set_title("B. Real-Time as_of Backfill Stress Test\n(2025–2026 Season, 28 Vintages, n=5,712)", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    ax2.text(
        0.5,
        0.04,
        "Lag-0 NHSN revisions: 63.25% revised >5% (median −8.11%) — single-season caveat: under-reporting damped post-peak overshoots.",
        transform=ax2.transAxes,
        fontsize=6.2,
        va="bottom",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor=OI_ORANGE, linewidth=0.8),
        zorder=5,
    )

    fig.suptitle("Data-Scarcity Crossover & Real-Time Surveillance Backfill Sensitivity (Tier 1 US)", y=1.02)
    fig.subplots_adjust(wspace=0.22, top=0.83, bottom=0.14, left=0.07, right=0.98)
    save_fig(fig, "fig4_scarcity_and_backfill")


def build_table2_and_fig5(lb: pd.DataFrame, arm_lb: pd.DataFrame, rt: pd.DataFrame, bl: pd.DataFrame) -> tuple[str, str]:
    # --- Table 2A: Tier 2 Armenia + All WHO Europe (Strictly Separated by Target) ---
    targets = [
        ("tier2_who_sari", "sari", "SARI Hospitalizations (counts)", 2),
        ("tier2_who_ili", "ili", "ILI Cases (counts)", 2),
        ("tier2_who_positivity", "positivity_rate", "FluNet Positivity Rate (0–1)", 4),
    ]
    model_order = [
        ("timesfm_3p0", "env_holiday"),
        ("timesfm_3p0", "univariate"),
        ("chronos_2", "env_holiday"),
        ("chronos_2", "univariate"),
        ("timesfm_2p5", "univariate"),
        ("lgbm_quantile", "env_holiday"),
        ("lgbm_quantile", "univariate"),
        ("harmonic_arimax", "env_holiday"),
        ("harmonic_arimax", "univariate"),
        ("autoets", "univariate"),
        ("flat_persistence", "univariate"),
        ("seasonal_naive_52w", "univariate"),
    ]

    md_lines = [
        "# Table 2. Tier 2 Armenia & WHO Europe Transfer Results and NCDC Deployment Matrix",
        "",
        "## Table 2A. Tier 2 Sentinel Surveillance Transfer (Strictly Separated Targets, h=1–4)",
        "",
    ]
    tex_2a = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Tier 2 Armenia (\texttt{ARM}) and WHO Europe comparator transfer results ($h$=1--4), strictly separated by surveillance target.}",
        r"\label{tab:tier2_transfer}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Target / Model & Covariate Tier & ARM Retro WIS (MASE, Cov80) & All-WHO Retro WIS (MASE, Cov80) & ARM Prosp.\ WIS \\",
        r"\midrule",
    ]

    for tier, tcol, ttitle, nd in targets:
        md_lines.extend(
            [
                f"### {ttitle}",
                "",
                "| Model | Covariate Tier | ARM Retro h=1–4 WIS (MASE, Cov80) | All-WHO Retro h=1–4 WIS (MASE, Cov80) | ARM Prosp. h=1–4 WIS |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        tex_2a.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{tex_escape(ttitle)}}}}} \\")
        arm_r = arm_lb.loc[(arm_lb["tier"] == tier) & (arm_lb["split"] == "retrospective") & (arm_lb["horizon_group"] == "h1_4")].set_index(["model", "covariate_set"])
        arm_p = arm_lb.loc[(arm_lb["tier"] == tier) & (arm_lb["split"] == "prospective") & (arm_lb["horizon_group"] == "h1_4")].set_index(["model", "covariate_set"])
        who_r = lb.loc[(lb["tier"] == tier) & (lb["scope"] == "all_WHO") & (lb["split"] == "retrospective") & (lb["horizon_group"] == "h1_4")].set_index(["model", "covariate_set"])
        best_arm_r = float(arm_r["wis"].min())
        best_who_r = float(who_r["wis"].min())

        for m, c in model_order:
            if (m, c) not in arm_r.index:
                continue
            aw, am, ac = float(arm_r.loc[(m, c), "wis"]), float(arm_r.loc[(m, c), "mase"]), float(arm_r.loc[(m, c), "cov_80"])
            ww, wm, wc = float(who_r.loc[(m, c), "wis"]), float(who_r.loc[(m, c), "mase"]), float(who_r.loc[(m, c), "cov_80"])
            ap = float(arm_p.loc[(m, c), "wis"]) if (m, c) in arm_p.index else np.nan
            s_arm_md = f"**{_fmt_num(aw, nd)}**" if np.isclose(aw, best_arm_r) else _fmt_num(aw, nd)
            s_who_md = f"**{_fmt_num(ww, nd)}**" if np.isclose(ww, best_who_r) else _fmt_num(ww, nd)
            md_lines.append(
                f"| {MODEL_SHORT.get(m, m)} | {COV_LABELS.get(c, c)} | {s_arm_md} ({am:.3f}, {_fmt_pct(ac)}) | {s_who_md} ({wm:.3f}, {_fmt_pct(wc)}) | {_fmt_num(ap, nd)} |"
            )
            s_arm_tx = rf"\textbf{{{_fmt_num(aw, nd)}}}" if np.isclose(aw, best_arm_r) else _fmt_num(aw, nd)
            s_who_tx = rf"\textbf{{{_fmt_num(ww, nd)}}}" if np.isclose(ww, best_who_r) else _fmt_num(ww, nd)
            tex_2a.append(
                f"{tex_escape(MODEL_SHORT.get(m, m))} & {tex_escape(COV_LABELS.get(c, c))} & {s_arm_tx} ({am:.3f}, {_fmt_pct_tex(ac)}) & {s_who_tx} ({wm:.3f}, {_fmt_pct_tex(wc)}) & {_fmt_num(ap, nd)} \\\\"
            )
        md_lines.append("")
        if tier != "tier2_who_positivity":
            tex_2a.append(r"\midrule")

    tex_2a.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{2pt}",
            r"\begin{minipage}{0.96\textwidth}\scriptsize",
            r"\textit{Notes:} WHO Europe comparators: ARM, GEO, BGR, ROU, EST, POL, LTU. Retrospective $h$=1--4: SARI ($n=404$ ARM, $n=1{,}848$--$1{,}882$ all WHO), ILI ($n=404$ ARM, $n=2{,}464$--$2{,}524$ all WHO), FluNet Positivity ($n=357$ ARM, $n=2{,}370$ all WHO). ARM Prospective $h$=1--4 has $n=30$ (9 origins; underpowered for confirmatory significance). Bold denotes lowest retrospective WIS within each target and scope (ARM prospective $n=30$ is left unbolded due to small sample size).",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )

    # --- Table 2B: Deployment & Licensing Matrix ---
    def _rt(model: str, tier: str, cov: str) -> tuple[float, float]:
        row = rt.loc[(rt["model"] == model) & (rt["tier"] == tier) & (rt["covariate_set"] == cov)].iloc[0]
        return float(row["runtime_s"]), float(row["peak_vram_mb"])

    t3_us_s, t3_us_v = _rt("timesfm_3p0", "tier1_us", "env_holiday_ed")
    t3_sa_s, t3_sa_v = _rt("timesfm_3p0", "tier2_who_sari", "env_holiday")
    c2_us_s, c2_us_v = _rt("chronos_2", "tier1_us", "env_holiday_ed")
    c2_sa_s, c2_sa_v = _rt("chronos_2", "tier2_who_sari", "env_holiday")
    t25_us_s, t25_us_v = _rt("timesfm_2p5", "tier1_us", "univariate")
    t25_sa_s, t25_sa_v = _rt("timesfm_2p5", "tier2_who_sari", "univariate")

    def _bl_rt(model: str, tier: str, cov: str) -> float:
        row = bl.loc[
            (bl["model"] == model)
            & (bl["tier"] == tier)
            & (bl["covariate_set"] == cov)
            & (bl["history"] == "full")
            & (bl["horizon_group"] == "h1_4")
        ].iloc[0]
        return float(row["runtime_s"])

    lgbm_us_s = _bl_rt("lgbm_quantile", "tier1_us", "env_holiday_ed")
    lgbm_sa_s = _bl_rt("lgbm_quantile", "tier2_who_sari", "env_holiday")
    ari_us_s = _bl_rt("harmonic_arimax", "tier1_us", "env_holiday_ed")
    ari_sa_s = _bl_rt("harmonic_arimax", "tier2_who_sari", "env_holiday")

    dep_rows = [
        ("TimesFM 3.0", "Non-Commercial Research (Google)", "Univariate + Past & Future Cov.", f"T4 GPU: {t3_us_s:.1f}s US / {t3_sa_s:.1f}s WHO SARI", f"{t3_us_v:,.1f} / {t3_sa_v:,.1f} MB", "Research benchmark only (license restricts routine NCDC ops)"),
        ("Chronos-2", "Apache-2.0 (Amazon)", "Univariate + Past & Future Cov.", f"T4 GPU: {c2_us_s:.1f}s US / {c2_sa_s:.1f}s WHO SARI", f"{c2_us_v:,.1f} / {c2_sa_v:,.1f} MB", "Primary open-license TSFM for Armenia NCDC (+ACI)"),
        ("TimesFM 2.5", "Apache-2.0 (Google)", "Univariate core (evaluated univariate)", f"T4 GPU: {t25_us_s:.1f}s US / {t25_sa_s:.1f}s WHO SARI", f"{t25_us_v:,.1f} / {t25_sa_v:,.1f} MB", "Open-license univariate fallback (strong WHO ILI/SARI)"),
        ("Global LightGBM Quantile", "MIT (Microsoft)", "Univariate + Past & Future Cov.", f"CPU: {lgbm_us_s:,.1f}s ({lgbm_us_s/60:.1f} min) US / {lgbm_sa_s:.1f}s ({lgbm_sa_s/60:.1f} min) WHO SARI", "N/A (CPU RAM)", "Co-primary tabular model (#1 ARM SARI 22.93) + per-region ACI"),
        ("Harmonic ARIMAX", "BSD-3 / Apache-2.0 (statsforecast)", "Fourier + Past Cov.", f"CPU: {ari_us_s:,.1f}s ({ari_us_s/60:.1f} min) US / {ari_sa_s:.1f}s ({ari_sa_s/60:.1f} min) WHO SARI", "N/A (CPU RAM)", "Transparent classical comparator for auditability"),
        ("CDC FluSight Ensemble", "Public Domain (US CDC Hub)", "Multi-team reference hub", "Published weekly (US only)", "N/A", "Reference benchmark only (not available for Armenia)"),
    ]

    md_lines.extend(
        [
            "## Table 2B. Practical Deployment & Licensing Matrix for Armenia NCDC",
            "",
            "| Model | License | Covariate Support | Full-Backtest Runtime (112 US / 113 WHO) | Peak VRAM (US / WHO SARI) | Operational Recommendation |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    tex_2b = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Operational deployment, runtime, peak VRAM, and licensing matrix for Armenia's NCDC.}",
        r"\label{tab:deployment_matrix}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{p{2.2cm}p{2.4cm}p{2.3cm}p{3.4cm}p{2.0cm}p{3.3cm}}",
        r"\toprule",
        r"Model & License & Covariate Support & Full-Backtest Runtime (112 US / 113 WHO) & Peak VRAM (US / SARI) & NCDC Recommendation \\",
        r"\midrule",
    ]
    for r in dep_rows:
        md_lines.append("| " + " | ".join(r) + " |")
        tex_2b.append(" & ".join(tex_escape(x) for x in r) + r" \\")
    md_lines.extend(
        [
            "",
            "*Notes:* Runtimes are logged full-backtest totals spanning 112 US / 113 WHO SARI rolling origins (including per-origin retraining for CPU baselines). Per weekly WHO origin, TSFM GPU inference is `<0.5s` (`0.20s` Chronos-2, `0.34s` TimesFM 3.0/2.5), and single-country weekly CPU inference is `<0.5s` (`~3.0–3.6s` per 7-country WHO refit).",
            "",
        ]
    )
    tex_2b.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{2pt}",
            r"\begin{minipage}{0.96\textwidth}\scriptsize",
            r"\textit{Notes:} Runtimes are logged full-backtest totals spanning 112 US / 113 WHO SARI rolling origins (including per-origin retraining for CPU baselines). Per weekly WHO origin, TSFM GPU inference is $<$0.5\,s (0.20\,s Chronos-2, 0.34\,s TimesFM~3.0/2.5), and single-country weekly CPU inference is $<$0.5\,s ($\sim$3.0--3.6\,s per 7-country WHO refit).",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )

    (TABLES_DIR / "table2_tier2_and_deployment.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_2a_s = "\n".join(tex_2a)
    tex_2b_s = "\n".join(tex_2b)
    (TABLES_DIR / "table2_tier2_and_deployment.tex").write_text(tex_2a_s + "\n\n" + tex_2b_s + "\n", encoding="utf-8")

    # --- Fig 5: Top row ARM transfer (3 separate targets), Bottom row Clinical Error Callouts ---
    fig = plt.figure(figsize=(13.4, 8.2))
    gs = GridSpec(2, 6, height_ratios=[0.95, 1.18], hspace=0.42, wspace=0.46, figure=fig)

    arm_models = [
        ("timesfm_3p0", "env_holiday", "TFM3\n(+Env)", OI_BLUE),
        ("chronos_2", "env_holiday", "Chr-2\n(+Env)", OI_GREEN),
        ("chronos_2", "univariate", "Chr-2\n(Univ)", OI_SKY),
        ("timesfm_2p5", "univariate", "TFM2.5\n(Univ)", OI_PURPLE),
        ("lgbm_quantile", "env_holiday", "LGBM\n(+Env)", OI_ORANGE),
        ("harmonic_arimax", "env_holiday", "ARIMAX\n(+Env)", OI_GRAY),
        ("flat_persistence", "univariate", "Flat\nPersist.", "#9EA7B0"),
    ]
    top_specs = [
        (gs[0, 0:2], "tier2_who_sari", "A1. Armenia SARI\n(Retro h=1–4, n=404)", "MASE", 0.90),
        (gs[0, 2:4], "tier2_who_ili", "A2. Armenia ILI\n(Retro h=1–4, n=404)", "MASE", 0.90),
        (gs[0, 4:6], "tier2_who_positivity", "A3. Armenia FluNet Positivity\n(Retro h=1–4, n=357)", "MASE", 0.78),
    ]
    for slot, tier, title, ylabel, ymax in top_specs:
        ax = fig.add_subplot(slot)
        sub = arm_lb.loc[(arm_lb["tier"] == tier) & (arm_lb["split"] == "retrospective") & (arm_lb["horizon_group"] == "h1_4")].set_index(["model", "covariate_set"])
        xs = np.arange(len(arm_models))
        vals = [float(sub.loc[(m, c), "mase"]) for m, c, _, _ in arm_models]
        wis_vals = [float(sub.loc[(m, c), "wis"]) for m, c, _, _ in arm_models]
        cols = [col for _, _, _, col in arm_models]
        ax.bar(xs, vals, color=cols, alpha=0.9, edgecolor="white", linewidth=0.5, zorder=2)
        best_i = int(np.argmin(vals))
        for i, (v, wv) in enumerate(zip(vals, wis_vals)):
            w_fmt = f"{wv:.3f}" if tier == "tier2_who_positivity" else f"{wv:.1f}"
            ax.text(i, v + 0.014, f"{v:.2f}\n({w_fmt})", ha="center", va="bottom", fontsize=5.7, fontweight="bold" if i == best_i else "normal", color=OI_BLACK)
        ax.set_xticks(xs)
        ax.set_xticklabels([x[2] for x in arm_models], fontsize=6.4)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", zorder=0)

    # Bottom-Left: US Tier 1 NY Post-Peak Holiday Overshoot (origin 2025-12-20)
    ax_ny = fig.add_subplot(gs[1, 0:3])
    us_panel = pd.read_parquet(PROCESSED_DIR / "us_weekly_panel.parquet")
    us_panel["week_end"] = pd.to_datetime(us_panel["week_end"])
    ny_obs = us_panel.loc[(us_panel["region"] == "NY") & (us_panel["week_end"] >= "2025-11-01") & (us_panel["week_end"] <= "2026-02-21")].sort_values("week_end")
    tfm3_us = pd.read_parquet(checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier="tier1_us", target_col="admissions", model="timesfm_3p0", covariate_set="env_holiday_ed"))
    tfm3_us["origin_date"] = pd.to_datetime(tfm3_us["origin_date"])
    tfm3_us["target_week_end"] = tfm3_us["origin_date"] + pd.to_timedelta(7 * tfm3_us["horizon"].astype(int), unit="D")
    ny_fc = tfm3_us.loc[(tfm3_us["region"] == "NY") & (tfm3_us["origin_date"] == pd.Timestamp("2025-12-20")) & tfm3_us["horizon"].isin(PRIMARY_HORIZONS)].sort_values("target_week_end")
    orig_pt_ny = ny_obs.loc[ny_obs["week_end"] == pd.Timestamp("2025-12-20")].iloc[0]

    ax_ny.plot(ny_obs["week_end"], ny_obs["admissions"], color=OI_BLACK, marker="o", markersize=4.5, linewidth=1.8, label="Observed Admissions", zorder=4)
    fc_dates = [orig_pt_ny["week_end"]] + list(ny_fc["target_week_end"])
    fc_med = [orig_pt_ny["admissions"]] + list(ny_fc["q0.5"])
    fc_lo = [orig_pt_ny["admissions"]] + list(ny_fc["q0.1"])
    fc_hi = [orig_pt_ny["admissions"]] + list(ny_fc["q0.9"])
    ax_ny.fill_between(fc_dates, fc_lo, fc_hi, color=OI_BLUE, alpha=0.22, label="TimesFM 3.0 (+Env+ED) 80% PI", zorder=2)
    ax_ny.plot(fc_dates, fc_med, color=OI_BLUE, marker="s", markersize=4.5, linestyle="--", linewidth=1.7, label="TimesFM 3.0 Median Forecast", zorder=3)
    ax_ny.axvline(pd.Timestamp("2025-12-20"), color=OI_VERMILION, linestyle=":", linewidth=1.2)
    ax_ny.annotate(
        "Holiday collapse (MLK wk):\nObs=1,233 vs q0.5=6,471\n(ED% fell 8.46%→1.92%)",
        xy=(pd.Timestamp("2026-01-17"), 1233),
        xytext=(pd.Timestamp("2025-11-03"), 9000),
        fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF2EE", edgecolor=OI_VERMILION, linewidth=0.75),
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=0.9),
        zorder=5,
    )
    ax_ny.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_ny.tick_params(axis="x", rotation=25)
    ax_ny.set_ylabel("Weekly Admissions")
    ax_ny.set_title("B. Clinical Error Case 1: US Tier 1 (NY Post-Peak Holiday Overshoot)\nOrigin 2025-12-20 (Christmas/New Year → MLK Day)", pad=8)
    ax_ny.grid(axis="y", zorder=0)
    ax_ny.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    # Bottom-Right: Armenia ARM SARI Cold-Snap & Yerevan PM2.5 Inversion Surges
    ax_ar = fig.add_subplot(gs[1, 3:6])
    who_panel = pd.read_parquet(PROCESSED_DIR / "who_europe_armenia_panel.parquet")
    who_panel["week_end"] = pd.to_datetime(who_panel["week_end"])
    ar_obs = who_panel.loc[(who_panel["region"] == "ARM") & (who_panel["week_end"] >= "2025-01-01") & (who_panel["week_end"] <= "2026-01-24")].sort_values("week_end")
    tfm3_ar = pd.read_parquet(checkpoint_path(DEFAULT_PREDICTIONS_DIR, tier="tier2_who_sari", target_col="sari", model="timesfm_3p0", covariate_set="env_holiday"))
    tfm3_ar["origin_date"] = pd.to_datetime(tfm3_ar["origin_date"])
    tfm3_ar["target_week_end"] = tfm3_ar["origin_date"] + pd.to_timedelta(7 * tfm3_ar["horizon"].astype(int), unit="D")

    ax_ar.plot(ar_obs["week_end"], ar_obs["sari"], color=OI_BLACK, marker="o", markersize=3.8, linewidth=1.6, label="Observed ARM SARI", zorder=4)
    for orig_str, col, lbl in [
        ("2025-02-22", OI_BLUE, "TimesFM 3.0 (+Env) [2025-02-22]"),
        ("2025-11-15", OI_VERMILION, "TimesFM 3.0 (+Env) [2025-11-15]"),
    ]:
        orig_ts = pd.Timestamp(orig_str)
        fc = tfm3_ar.loc[(tfm3_ar["region"] == "ARM") & (tfm3_ar["origin_date"] == orig_ts) & tfm3_ar["horizon"].isin(PRIMARY_HORIZONS)].sort_values("target_week_end")
        op = ar_obs.loc[ar_obs["week_end"] == orig_ts].iloc[0]
        fd = [op["week_end"]] + list(fc["target_week_end"])
        fm = [op["sari"]] + list(fc["q0.5"])
        fl = [op["sari"]] + list(fc["q0.1"])
        fh = [op["sari"]] + list(fc["q0.9"])
        ax_ar.fill_between(fd, fl, fh, color=col, alpha=0.20, zorder=2)
        ax_ar.plot(fd, fm, color=col, linestyle="--", marker="s", markersize=3.6, linewidth=1.5, label=lbl, zorder=3)

    ax_ar.annotate(
        "Mar 1 cold snap\n(−3.6°C, z=−1.63):\ny=323 vs q0.5=108",
        xy=(pd.Timestamp("2025-03-01"), 323),
        xytext=(pd.Timestamp("2025-04-12"), 272),
        fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF6FC", edgecolor=OI_BLUE, linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=0.85),
        zorder=5,
    )
    ax_ar.annotate(
        "Dec 13–20 PM2.5 inversion\n(17.4 µg/m³, z=+2.01; pos 0%→26.2%):\ny=205 vs 87 (Dec 20: y=285)",
        xy=(pd.Timestamp("2025-12-13"), 205),
        xytext=(pd.Timestamp("2025-05-02"), 192),
        fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF2EE", edgecolor=OI_VERMILION, linewidth=0.7),
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=0.85),
        zorder=5,
    )
    ax_ar.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax_ar.tick_params(axis="x", rotation=25)
    ax_ar.set_ylabel("Weekly Sentinel SARI Cases")
    ax_ar.set_ylim(0, 405)
    ax_ar.set_title("C. Clinical Error Case 2: Armenia (ARM) SARI Surges\nCold Snap (Mar 2025) & Yerevan PM2.5 Inversion (Dec 2025)", pad=8)
    ax_ar.grid(axis="y", zorder=0)
    ax_ar.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")

    fig.suptitle("Tier 2 Armenia (ARM) Zero-Shot Transfer Across Surveillance Targets & Clinical Error Analysis", y=0.98)
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.06, right=0.98)
    save_fig(fig, "fig5_armenia_transfer_and_errors")
    return tex_2a_s, tex_2b_s


def write_consolidated_latex(tex1: str, tex2a: str, tex2b: str) -> None:
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    ov = pd.read_csv(RESULTS_DIR / "aci_summary_overall.csv")
    bf = pd.read_csv(RESULTS_DIR / "backfill_penalty_summary.csv")

    # Table S1: ACI Summary (Tier 1 US Retro h=1–4 & h=5–8)
    s1 = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Supplementary Table S1. Adaptive Conformal Inference (ACI) calibration summary on Tier 1 US Retrospective forecasts (2023--2026).}",
        r"\label{tab:supp_aci}",
        r"\scriptsize",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model (Cov.\ Tier) & Horizon / Group & Raw Cov80 & ACI Cov80 & Raw W80 & ACI W80 & Raw Cov95 & ACI Cov95 \\",
        r"\midrule",
    ]
    sub_ov = ov.loc[(ov["tier"] == "tier1_us") & (ov["split"] == "retrospective")].sort_values(["model", "covariate_set", "horizon_group", "aci_group"])
    for _, r in sub_ov.iterrows():
        lbl = f"{MODEL_SHORT.get(r['model'], r['model'])} ({COV_LABELS.get(r['covariate_set'], r['covariate_set'])})"
        hg = "$h$=1--4" if r["horizon_group"] == "h1_4" else "$h$=5--8"
        grp = "Per-region" if r["aci_group"] == "region" else "Quartile (rescaled)"
        s1.append(
            f"{tex_escape(lbl)} & {hg}, {grp} & {_fmt_pct_tex(r['raw_cov80'])} & {_fmt_pct_tex(r['aci_cov80'])} & {r['raw_w80']:.1f} & {r['aci_w80']:.1f} & {_fmt_pct_tex(r['raw_cov95'])} & {_fmt_pct_tex(r['aci_cov95'])} \\\\"
        )
    s1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    # Table S2: Real-Time Backfill Summary
    s2 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Supplementary Table S2. 2025--2026 real-time \texttt{as\_of} backfill stress test across 28 weekly US vintages ($n=5{,}712$ per horizon group).}",
        r"\label{tab:supp_backfill}",
        r"\scriptsize",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Cov.\ Tier & Horizon & WIS Final & WIS RT & $\Delta$WIS & $\Delta$\% & Cov80 (F / RT) \\",
        r"\midrule",
    ]
    for _, r in bf.sort_values(["horizon_group", "model", "covariate_set"]).iterrows():
        hg = "$h$=1--4" if r["horizon_group"] == "h1_4" else "$h$=5--8"
        s2.append(
            f"{tex_escape(MODEL_SHORT.get(r['model'], r['model']))} & {tex_escape(COV_LABELS.get(r['covariate_set'], r['covariate_set']))} & {hg} & {r['wis_finalized']:.2f} & {r['wis_real_time']:.2f} & {r['backfill_penalty_wis']:+.2f} & {r['penalty_pct']:+.2f}\\% & {_fmt_pct_tex(r['cov80_finalized'])} / {_fmt_pct_tex(r['cov80_real_time'])} \\\\"
        )
    s2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    out = "\n\n".join(
        [
            "% Auto-generated by src/analysis/make_figures.py — do not edit manually.",
            "% Requires \\usepackage{booktabs}",
            tex1,
            tex2a,
            tex2b,
            "\n".join(s1),
            "\n".join(s2),
        ]
    )
    (MANUSCRIPT_DIR / "tables_latex.tex").write_text(out + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    lb = pd.read_csv(RESULTS_DIR / "gate4_unified_leaderboard.csv")
    arm_lb = pd.read_csv(RESULTS_DIR / "gate4_armenia_leaderboard.csv")
    rt = pd.read_csv(DEFAULT_PREDICTIONS_DIR / "tsfm_runtime_metrics.csv")
    bl = pd.read_csv(DEFAULT_PREDICTIONS_DIR / "baseline_leaderboard.csv")
    stats_us = pd.read_csv(TABLES_DIR / "stats_tier1_us_overall.csv")
    stats_phase = pd.read_csv(TABLES_DIR / "stats_tier1_us_by_phase.csv")

    tex1 = build_table1_and_fig1(lb, stats_us)
    build_fig2_turning_points_and_equity(stats_phase)
    build_fig3_aci_calibration()
    build_fig4_scarcity_and_backfill(lb)
    tex2a, tex2b = build_table2_and_fig5(lb, arm_lb, rt, bl)
    write_consolidated_latex(tex1, tex2a, tex2b)

    print("Phase 7 figures & tables generated successfully.")
    for p in sorted(FIGURES_DIR.glob("fig*")):
        print(f"  {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    for p in [
        TABLES_DIR / "table1_us_leaderboard.md",
        TABLES_DIR / "table1_us_leaderboard.tex",
        TABLES_DIR / "table2_tier2_and_deployment.md",
        TABLES_DIR / "table2_tier2_and_deployment.tex",
        TABLES_DIR / "tier1_us_by_phase_summary.csv",
        TABLES_DIR / "tier1_us_by_quartile_summary.csv",
        MANUSCRIPT_DIR / "tables_latex.tex",
    ]:
        print(f"  {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
