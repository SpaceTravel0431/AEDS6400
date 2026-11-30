#!/usr/bin/env python3
"""
03_interpret_and_plot.py

Computes strictly out-of-sample (2025 test set) interpretability diagnostics:
  1. Raw-feature (pre-encoding) permutation importance for HistGradientBoosting vs. Ridge
     (operating on raw DataFrames prior to encoding so categorical predictors are
     evaluated as unified features without one-hot fragmentation).
  2. Stratified Partial Dependence Plots (PDP) contrasting HistGradientBoosting
     and Ridge across Chicago's North/Lakefront vs. Inland South/West submarkets.

Generates three publication-quality static PNG figures in results/figures/:
  - fig1_chicago_spatial_and_distribution.png
  - fig2_oos_accuracy_and_equity.png
  - fig3_interpretability_pdp_and_importance.png
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import warnings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
_MPL_CACHE_DIR = os.path.join(BASE_DIR, ".mplconfig")
os.makedirs(_MPL_CACHE_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CACHE_DIR)
atexit.register(lambda: shutil.rmtree(_MPL_CACHE_DIR, ignore_errors=True))

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.inspection import partial_dependence, permutation_importance

from pipeline_utils import (  # noqa: E402
    FEATURE_LABELS,
    FULL_CAT_COLS,
    FULL_NUM_COLS,
    prepare_feature_frame,
)

warnings.filterwarnings("ignore", category=UserWarning)

PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TBL_DIR = os.path.join(BASE_DIR, "results", "tables")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")

NAVY = "#011F5B"
RED = "#990000"
STEEL = "#2E6B9E"
TEAL = "#1F7A6E"
AMBER = "#C97A16"
SLATE = "#4A5568"

LAKEFRONT_POINTS = np.array([
    [42.023, -87.665],
    [41.998, -87.656],
    [41.969, -87.646],
    [41.944, -87.638],
    [41.921, -87.630],
    [41.898, -87.619],
    [41.882, -87.613],
    [41.855, -87.608],
    [41.825, -87.601],
    [41.795, -87.580],
    [41.760, -87.562],
    [41.720, -87.528],
])


def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "text.parse_math": False,
        "font.family": "sans-serif",
        "font.size": 10.0,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "grid.color": "#ebebeb",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
    })


def compute_permutation_importance(
    hgb_pipe, ridge_pipe, X_test: pd.DataFrame, y_test: np.ndarray
) -> pd.DataFrame:
    print("Computing OOS grouped permutation importance (n_repeats=15) on 2025 test set...")
    pi_hgb = permutation_importance(
        hgb_pipe, X_test, y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=15,
        random_state=6400,
        n_jobs=-1,
    )
    pi_ridge = permutation_importance(
        ridge_pipe, X_test, y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=15,
        random_state=6400,
        n_jobs=-1,
    )
    df_pi = pd.DataFrame({
        "feature": list(X_test.columns),
        "label": [FEATURE_LABELS.get(c, c) for c in X_test.columns],
        "hgb_importance_mean": pi_hgb.importances_mean,
        "hgb_importance_std": pi_hgb.importances_std,
        "ridge_importance_mean": pi_ridge.importances_mean,
        "ridge_importance_std": pi_ridge.importances_std,
    }).sort_values("hgb_importance_mean", ascending=False).reset_index(drop=True)
    df_pi.to_csv(os.path.join(PROC_DIR, "permutation_importance_2025.csv"), index=False)
    print("Top 10 OOS features (HistGradientBoosting vs. Ridge):")
    print(df_pi[["label", "hgb_importance_mean", "ridge_importance_mean"]].head(10).to_string(index=False))
    return df_pi


def compute_stratified_pdp(
    hgb_pipe, ridge_pipe, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, int, int]:
    print("Computing stratified Partial Dependence curves for house_age across Chicago submarkets...")
    north_lake = X_test[(X_test["dist_lake_km"] <= 4.0) & (X_test["lat"] >= 41.88)].copy()
    south_west_all = X_test[(X_test["dist_lake_km"] > 6.0) & (X_test["lat"] < 41.88)].copy()
    south_west = south_west_all.sample(n=min(1000, len(south_west_all)), random_state=6400).copy()

    age_grid = np.linspace(5.0, 125.0, 25)
    rows = []
    for model_name, pipe in [("HistGradientBoosting", hgb_pipe), ("Ridge Regression", ridge_pipe)]:
        for region_name, sub_df in [
            ("North Side / Lakefront (<=4 km to Lake)", north_lake),
            ("Inland South / West (>6 km to Lake)", south_west),
        ]:
            res = partial_dependence(
                pipe,
                sub_df,
                features=["house_age"],
                custom_values={"house_age": age_grid},
                kind="average",
            )
            vals = res["average"][0]
            delta_log = vals - vals[0]
            pct_vs_5yr = (np.exp(delta_log) - 1.0) * 100.0
            for a, raw_l, d_l, pct in zip(age_grid, vals, delta_log, pct_vs_5yr):
                rows.append({
                    "model": model_name,
                    "region": region_name,
                    "house_age": float(a),
                    "pdp_log_price": float(raw_l),
                    "delta_log_vs_5yr": float(d_l),
                    "pct_change_vs_5yr": float(pct),
                })

    pdp_df = pd.DataFrame(rows)
    pdp_df.to_csv(os.path.join(PROC_DIR, "pdp_interaction_2025.csv"), index=False)
    return pdp_df, len(north_lake), len(south_west)


def build_fig1(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # --- Panel A: Spatial distribution of Chicago SF sales ---
    df_plot = df.sample(frac=1.0, random_state=6400)
    vmin, vmax = np.log10(45_000), np.log10(1_800_000)
    sc = ax1.scatter(
        df_plot["lon"], df_plot["lat"],
        c=np.clip(np.log10(df_plot["sale_price"]), vmin, vmax),
        cmap="RdYlBu_r", s=3.5, alpha=0.55, edgecolors="none", rasterized=True,
    )
    ax1.plot(
        LAKEFRONT_POINTS[:, 1], LAKEFRONT_POINTS[:, 0],
        color="#1d4ed8", lw=2.2, ls="-", label="Lake Michigan Shoreline",
    )
    ax1.scatter(
        [-87.6298], [41.8781],
        marker="*", s=160, color="white", edgecolors="black", linewidths=1.0, zorder=6,
        label="The Loop (CBD)",
    )
    ax1.text(-87.585, 41.955, "Lake\nMichigan", color="#1e3a8a", fontsize=8.8, fontweight="bold")

    cbar = plt.colorbar(sc, ax=ax1, fraction=0.044, pad=0.03)
    tick_dollars = [50_000, 150_000, 300_000, 600_000, 1_500_000]
    cbar.set_ticks([np.log10(v) for v in tick_dollars])
    cbar.set_ticklabels(["$50k", "$150k", "$300k", "$600k", "$1.5M+"])
    cbar.set_label("Recorded Sale Price ($)", fontsize=9.2)

    ax1.set_aspect(1.0 / np.cos(np.radians(41.88)))
    ax1.set_xlim(-87.86, -87.52)
    ax1.set_ylim(41.64, 42.03)
    ax1.set_xticks([-87.80, -87.70, -87.60])
    ax1.set_title("A. Spatial Gradient: Chicago Single-Family Sales (2023–2025)", pad=10)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    # --- Panel B: Log price distributions (Train vs Test) ---
    train_log = df[df["year"].isin([2023, 2024])]["log_sale_price"].to_numpy()
    test_log = df[df["year"] == 2025]["log_sale_price"].to_numpy()

    bins = np.linspace(np.log(25_000), np.log(3_500_000), 48)
    ax2.hist(
        train_log, bins=bins, density=True, alpha=0.35, color=NAVY, edgecolor="white",
        label=f"Training: 2023–2024 (N = {len(train_log):,})",
    )
    ax2.hist(
        test_log, bins=bins, density=True, alpha=0.30, color=RED, edgecolor="white",
        label=f"Out-of-Time Test: 2025 (N = {len(test_log):,})",
    )

    x_grid = np.linspace(np.log(25_000), np.log(3_500_000), 300)
    ax2.plot(x_grid, gaussian_kde(train_log)(x_grid), color=NAVY, lw=2.2)
    ax2.plot(x_grid, gaussian_kde(test_log)(x_grid), color=RED, lw=2.2)

    med_tr = float(np.median(np.exp(train_log)))
    med_te = float(np.median(np.exp(test_log)))
    ax2.axvline(np.log(med_tr), color=NAVY, lw=1.7, ls="--")
    ax2.axvline(np.log(med_te), color=RED, lw=1.7, ls="--")

    ax2.text(
        0.97, 0.72,
        (
            f"Train Median: ${med_tr:,.0f}\n"
            f"Test Median:  ${med_te:,.0f}\n"
            f"YoY Shift:    +{(med_te / med_tr - 1) * 100:.1f}%"
        ),
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    dollar_ticks = [50_000, 150_000, 300_000, 600_000, 1_500_000, 3_000_000]
    ax2.set_xticks([np.log(v) for v in dollar_ticks])
    ax2.set_xticklabels(["$50k", "$150k", "$300k", "$600k", "$1.5M", "$3M"])
    ax2.set_xlim(np.log(24_000), np.log(3_500_000))
    ax2.set_title("B. Log Sale-Price Distribution: Train vs. 2025 Test", pad=10)
    ax2.set_xlabel("Sale Price (Log Scale)")
    ax2.set_ylabel("Probability Density")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.4)

    plt.tight_layout(pad=1.6)
    out = os.path.join(FIG_DIR, "fig1_chicago_spatial_and_distribution.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def build_fig2(pred_df: pd.DataFrame, decile_df: pd.DataFrame, tbl3: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))

    # --- Panel A: Actual vs Predicted (2025 OOS) ---
    p_act = pred_df["sale_price"].to_numpy()
    p_hgb = pred_df["pred_price_hist_gbr"].to_numpy()

    ax1.scatter(
        p_act, p_hgb, s=5, alpha=0.14, color=STEEL, edgecolors="none", rasterized=True,
        label="2025 Individual Sales (HistGBR)",
    )

    # Decile median calibration curves for Core OLS vs HistGBR
    dec_actual = decile_df["median_actual_price"].to_numpy()
    dec_ols_pred = dec_actual * decile_df["median_ratio_core_ols"].to_numpy()
    dec_hgb_pred = dec_actual * decile_df["median_ratio_hist_gbr"].to_numpy()

    ax1.plot(
        dec_actual, dec_ols_pred, color=AMBER, lw=2.3, ls="--", marker="s", markersize=5.0,
        label="Core Hedonic OLS (Decile Medians)", zorder=5,
    )
    ax1.plot(
        dec_actual, dec_hgb_pred, color=NAVY, lw=2.5, ls="-", marker="o", markersize=5.2,
        label="HistGradientBoosting (Decile Medians)", zorder=6,
    )

    lims = [25_000, 4_500_000]
    ax1.plot(lims, lims, color="#222222", lw=1.3, ls=":", label="45° Perfect Valuation", zorder=4)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)

    ticks = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000]
    tick_lbls = ["$50k", "$100k", "$250k", "$500k", "$1M", "$2.5M"]
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(tick_lbls)
    ax1.set_yticks(ticks)
    ax1.set_yticklabels(tick_lbls)

    ols_r = tbl3[tbl3["Model"] == "Core Hedonic OLS"].iloc[0]
    rid_r = tbl3[tbl3["Model"] == "Ridge Regression"].iloc[0]
    hgb_r = tbl3[tbl3["Model"] == "HistGradientBoosting"].iloc[0]
    ax1.text(
        0.97, 0.05,
        (
            f"Core OLS: Log-R²={ols_r['Test Log-R2']}, MdAPE={ols_r['MdAPE (%)']}\n"
            f"Ridge:    Log-R²={rid_r['Test Log-R2']}, MdAPE={rid_r['MdAPE (%)']}\n"
            f"HistGBR:  Log-R²={hgb_r['Test Log-R2']}, MdAPE={hgb_r['MdAPE (%)']}"
        ),
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )

    ax1.set_title("A. 2025 Out-of-Sample Fit & Decile Calibration", pad=10)
    ax1.set_xlabel("Actual 2025 Sale Price (Log Scale)")
    ax1.set_ylabel("Predicted Sale Price (Log Scale)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.1)

    # --- Panel B: Vertical Valuation Equity across 2025 Price Deciles ---
    x = decile_df["decile_num"].to_numpy()
    ax2.axhspan(0.95, 1.05, color="#dcfce7", alpha=0.8, label="Illustrative ±5% Reference Band (0.95–1.05)")
    ax2.axhline(1.0, color="#333333", lw=1.1, ls=":")

    specs = [
        ("Core Hedonic OLS", "core_ols", AMBER, "--", "s", 1.9),
        ("Ridge Regression", "ridge", STEEL, "-", "^", 2.2),
        ("Random Forest", "random_forest", TEAL, "-.", "d", 2.0),
        ("HistGradientBoosting", "hist_gbr", RED, "-", "o", 2.5),
    ]
    for label, slug, col, ls, mk, lw in specs:
        row_m = tbl3[tbl3["Model"] == label].iloc[0]
        full_lbl = f"{label} (PRD {row_m['PRD']}, PRB {row_m['PRB']})"
        ax2.plot(
            x, decile_df[f"median_ratio_{slug}"],
            color=col, ls=ls, lw=lw, marker=mk, markersize=5.2, label=full_lbl,
        )

    ax2.set_xticks(x)
    x_lbls = [
        f"D{int(d)}\n(${p/1e3:.0f}k)" if p < 1_000_000 else f"D{int(d)}\n(${p/1e6:.2f}M)"
        for d, p in zip(decile_df["decile_num"], decile_df["median_actual_price"])
    ]
    ax2.set_xticklabels(x_lbls, fontsize=8.0)
    ax2.set_ylim(0.68, 2.68)
    ax2.set_title("B. Vertical Equity: Median Sales Ratio (Predicted / Actual)", pad=10)
    ax2.set_xlabel("2025 Actual Sale-Price Decile (Median Price)")
    ax2.set_ylabel("Median Assessment-to-Sale Ratio")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    plt.tight_layout(pad=1.6)
    out = os.path.join(FIG_DIR, "fig2_oos_accuracy_and_equity.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def build_fig3(pi_df: pd.DataFrame, pdp_df: pd.DataFrame, n_nl: int, n_sw: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # --- Panel A: Grouped OOS Permutation Importance (Top 12) ---
    top12 = pi_df.head(12).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top12))
    h = 0.37

    ax1.barh(
        y_pos + h / 2, top12["hgb_importance_mean"], xerr=top12["hgb_importance_std"],
        height=h, color=NAVY, alpha=0.92, capsize=2.5,
        label="HistGradientBoosting (2025 OOS)",
    )
    ax1.barh(
        y_pos - h / 2, top12["ridge_importance_mean"], xerr=top12["ridge_importance_std"],
        height=h, color=STEEL, alpha=0.68, capsize=2.5,
        label="Ridge Regression (2025 OOS)",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top12["label"], fontsize=8.8)
    ax1.set_title("A. Raw-Feature OOS Permutation Importance (Top 12)", pad=10)
    ax1.set_xlabel("Increase in Test Log-RMSE When Feature Permuted")
    ax1.set_xlim(0, max(top12["hgb_importance_mean"].max(), top12["ridge_importance_mean"].max()) * 1.15)
    ax1.grid(True, axis="x")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.3)

    # --- Panel B: Stratified PDP for House Age across Submarkets ---
    ax2.axhline(0.0, color="#666666", lw=1.0, ls=":")

    curve_specs = [
        ("HistGradientBoosting", "North Side / Lakefront (<=4 km to Lake)", f"HistGBR: North / Lakefront (n={n_nl:,})", NAVY, "-", 2.6),
        ("HistGradientBoosting", "Inland South / West (>6 km to Lake)", f"HistGBR: Inland South / West (n={n_sw:,})", RED, "-", 2.6),
        ("Ridge Regression", "North Side / Lakefront (<=4 km to Lake)", "Ridge: Identical Linear Slope (All Chicago)", STEEL, "--", 2.1),
    ]
    for mod, reg, lbl, col, ls, lw in curve_specs:
        sub = pdp_df[(pdp_df["model"] == mod) & (pdp_df["region"] == reg)].sort_values("house_age")
        ax2.plot(sub["house_age"], sub["pct_change_vs_5yr"], color=col, ls=ls, lw=lw, label=lbl)

    # Annotate vintage divergence at age 125
    hgb_nl_end = pdp_df[
        (pdp_df["model"] == "HistGradientBoosting")
        & (pdp_df["region"] == "North Side / Lakefront (<=4 km to Lake)")
    ].sort_values("house_age").iloc[-1]["pct_change_vs_5yr"]
    hgb_sw_end = pdp_df[
        (pdp_df["model"] == "HistGradientBoosting")
        & (pdp_df["region"] == "Inland South / West (>6 km to Lake)")
    ].sort_values("house_age").iloc[-1]["pct_change_vs_5yr"]
    rid_sub = pdp_df[
        (pdp_df["model"] == "Ridge Regression")
        & (pdp_df["region"] == "North Side / Lakefront (<=4 km to Lake)")
    ].sort_values("house_age")
    rid_end = rid_sub.iloc[-1]["pct_change_vs_5yr"]
    rid_115 = rid_sub.loc[rid_sub["house_age"] == 115.0, "pct_change_vs_5yr"].iloc[0]

    ax2.annotate(
        f"Flat Age Discount ({hgb_nl_end:+.1f}%)",
        xy=(125, hgb_nl_end), xytext=(65, -4.2),
        fontsize=8.2, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
    )
    ax2.annotate(
        f"Ridge Uniform Age Discount ({rid_end:+.1f}%)",
        xy=(115, rid_115), xytext=(68, -14.2),
        fontsize=8.0, fontweight="bold", color=STEEL,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=STEEL, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=1.1),
    )
    ax2.annotate(
        f"Steeper Age Discount ({hgb_sw_end:+.1f}%)",
        xy=(123, hgb_sw_end), xytext=(32, -29.5),
        fontsize=8.2, fontweight="bold", color=RED,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=RED, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
    )

    ax2.set_xlim(5, 128)
    ax2.set_ylim(-35, 13.5)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f%%"))
    ax2.set_title("B. Stratified Partial Dependence: House Age x Location", pad=10)
    ax2.set_xlabel("House Age (Years Since Construction)")
    ax2.set_ylabel("Predicted Price Difference vs. Age 5 (%)")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.1)

    plt.tight_layout(pad=1.6)
    out = os.path.join(FIG_DIR, "fig3_interpretability_pdp_and_importance.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main() -> None:
    setup_matplotlib_style()
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_csv(
        os.path.join(PROC_DIR, "chicago_sf_sales_2023_2025.csv"),
        dtype={"pin": str, "nbhd": str, "class": str},
        low_memory=False,
    )
    pred_df = pd.read_csv(os.path.join(PROC_DIR, "oos_predictions_2025.csv"), dtype={"pin": str})
    decile_df = pd.read_csv(os.path.join(PROC_DIR, "oos_decile_equity_2025.csv"))
    tbl3 = pd.read_csv(os.path.join(TBL_DIR, "table3_oos_performance_and_equity.csv"), dtype=str)
    arts = joblib.load(os.path.join(PROC_DIR, "fitted_models.joblib"))

    test_df = df[df["year"] == 2025].copy().reset_index(drop=True)
    X_test_full = prepare_feature_frame(test_df, FULL_NUM_COLS, FULL_CAT_COLS)
    y_test = test_df["log_sale_price"].to_numpy(dtype=float)

    pi_df = compute_permutation_importance(
        arts["hist_gbr"]["pipeline"], arts["ridge"]["pipeline"], X_test_full, y_test
    )
    pdp_df, n_nl, n_sw = compute_stratified_pdp(
        arts["hist_gbr"]["pipeline"], arts["ridge"]["pipeline"], X_test_full
    )

    build_fig1(df)
    build_fig2(pred_df, decile_df, tbl3)
    build_fig3(pi_df, pdp_df, n_nl, n_sw)


if __name__ == "__main__":
    main()
