#!/usr/bin/env python3
"""
03_build_figures.py

Generates publication-quality static PNG figures for Blog Post 9
using a consistent Penn Navy (#011F5B) / Penn Red (#990000) visual identity.
"""

import atexit
import os
import shutil

_SCRIPT_BASE = os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MPL_CACHE_DIR = os.path.join(_SCRIPT_BASE, ".mplconfig")
os.makedirs(_MPL_CACHE_DIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CACHE_DIR)
atexit.register(lambda: shutil.rmtree(_MPL_CACHE_DIR, ignore_errors=True))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker


NAVY = "#011F5B"
RED = "#990000"
STEEL = "#2E6B9E"
TEAL = "#1F7A6E"
AMBER = "#C97A16"
PURPLE = "#6B3FA0"
SLATE = "#4A5568"
GRAY = "#888888"


def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "text.parse_math": False,
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13.5,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "grid.color": "#ebebeb",
        "grid.linestyle": "--",
        "grid.alpha": 0.75,
    })


def build_fig1_classroom(raw_dir: str, proc_dir: str, fig_dir: str) -> None:
    df_class = pd.read_excel(os.path.join(raw_dir, "Full_Results.xlsx")).dropna()
    cs = pd.read_csv(os.path.join(proc_dir, "classroom_45teams_summary.csv")).iloc[0]
    daily = pd.read_csv(os.path.join(proc_dir, "two_portfolios_daily_sep_nov_2026.csv"))
    daily["date_dt"] = pd.to_datetime(daily["date"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # --- Panel A: Classroom N=45 Teams Histogram ---
    bins = np.linspace(84, 128, 16)
    p1_k = df_class["portfolio1"] / 1000.0
    p2_k = df_class["portfolio2"] / 1000.0

    ax1.hist(
        p1_k, bins=bins, alpha=0.55, color=NAVY, edgecolor="white",
        label=f"Portfolio 1: Intuition (Mean ${cs['p1_mean']/1e3:.1f}k, SD ${cs['p1_sd']/1e3:.1f}k)",
    )
    ax1.hist(
        p2_k, bins=bins, alpha=0.45, color=RED, edgecolor="white",
        label=f"Portfolio 2: Indicator-Guided (Mean ${cs['p2_mean']/1e3:.1f}k, SD ${cs['p2_sd']/1e3:.1f}k)",
    )
    ax1.axvline(cs["p1_mean"] / 1000.0, color=NAVY, lw=2.0, ls="--")
    ax1.axvline(cs["p2_mean"] / 1000.0, color=RED, lw=2.0, ls="--")
    ax1.axvline(100.0, color="#333333", lw=1.1, ls=":", label="Initial Capital ($100k)")

    ax1.text(
        0.97, 0.96,
        (
            f"Paired Diff (P2 − P1): +${cs['mean_diff_p2_minus_p1']:,.0f}\n"
            f"Paired t = {cs['paired_t_stat']:.2f} (p = {cs['paired_t_pvalue']:.4f})\n"
            f"95% Boot CI: [−${abs(cs['boot_ci_low']):,.0f}, +${cs['boot_ci_high']:,.0f}]"
        ),
        transform=ax1.transAxes,
        ha="right", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )
    ax1.set_title("A. Classroom Experiment (N = 45 Teams)", pad=10)
    ax1.set_xlabel("Terminal Portfolio Value ($ Thousands)")
    ax1.set_ylabel("Number of Student Teams")
    ax1.set_ylim(0, 14.2)
    ax1.grid(True, axis="y")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.3,
    )

    # --- Panel B: Our Two Portfolios (Sept 1 – Nov 1, 2026) ---
    styles = {
        "Illustrative Intuition-Based Portfolio": {"color": NAVY, "lw": 2.4, "ls": "-"},
        "Portfolio 2: Model-Based": {"color": RED, "lw": 2.4, "ls": "-"},
        "S&P 500 Benchmark (SPY)": {"color": SLATE, "lw": 1.8, "ls": "--"},
    }
    for name, st in styles.items():
        sub = daily[daily["portfolio"] == name].sort_values("date_dt")
        end_val = sub["portfolio_value"].iloc[-1]
        end_ret = (end_val / 100000.0 - 1.0) * 100.0
        lbl = f"{name} (${end_val:,.0f}, {end_ret:+.2f}%)"
        ax2.plot(sub["date_dt"], sub["portfolio_value"] / 1000.0, label=lbl, **st)

    ax2.axhline(100.0, color="#999999", lw=1.0, ls=":")
    ax2.set_title("B. Our Two-Portfolio Simulation (Sept 1 – Oct 30, 2026)", pad=10)
    ax2.set_xlabel("Trading Date (2026)")
    ax2.set_ylabel("Portfolio Value ($ Thousands)")
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0fk"))
    ax2.grid(True)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.3,
    )

    plt.tight_layout(pad=1.6)
    plt.savefig(os.path.join(fig_dir, "fig1_classroom_experiment.png"), dpi=300, bbox_inches="tight")
    plt.close()


def build_fig2_tuning_and_importance(proc_dir: str, fig_dir: str) -> None:
    curves = pd.read_csv(os.path.join(proc_dir, "validation_tuning_curves.csv"))
    t2 = pd.read_csv(os.path.join(os.path.dirname(fig_dir), "tables", "table2_validation_hyperparameters.csv"))
    imp = pd.read_csv(os.path.join(proc_dir, "feature_importances.csv")).sort_values(
        "gbr_importance", ascending=True
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    # --- Panel A: Validation RMSE vs Trees (Bias-Variance Tradeoff) ---
    cfg_styles = {
        "Depth 1 (Stumps), lr=0.03": {"color": TEAL, "ls": "--", "marker": "s", "lw": 1.8},
        "Depth 2, lr=0.03": {"color": NAVY, "ls": "-", "marker": "o", "lw": 2.5},
        "Depth 3, lr=0.05": {"color": STEEL, "ls": "-.", "marker": "^", "lw": 1.8},
        "Depth 5, lr=0.05 (Original Depth)": {"color": AMBER, "ls": "-", "marker": "d", "lw": 1.9},
        "Depth 5, lr=0.15 (Aggressive)": {"color": RED, "ls": "-", "marker": "v", "lw": 2.0},
    }
    for cfg, st in cfg_styles.items():
        sub = curves[curves["config"] == cfg].sort_values("n_estimators")
        ax1.plot(sub["n_estimators"], sub["val_rmse"] * 100.0, label=cfg, markersize=4.5, **st)

    sel = t2[t2["Selected"] == "Yes"].iloc[0]
    sel_n = float(sel["Best N Trees"])
    sel_rmse = float(sel["Val RMSE at Best N"]) * 100.0
    ax1.scatter(
        [sel_n], [sel_rmse],
        s=190, marker="*", color="#facc15", edgecolors=NAVY, linewidths=1.3, zorder=6,
        label=f"Selected: {sel['Configuration']} (n={int(sel_n)})",
    )
    ax1.annotate(
        f"Selected n={int(sel_n)}\nVal RMSE={sel_rmse:.3f}%",
        xy=(sel_n, sel_rmse),
        xytext=(sel_n + 42, sel_rmse - 0.14),
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
    )

    ax1.set_title("A. Validation RMSE (2023 H2, label_end_date < 2024-01-01)", pad=10)
    ax1.set_xlabel("Number of Boosting Trees (n_estimators)")
    ax1.set_ylabel("Validation RMSE (% 20-Day Excess Return)")
    ax1.set_ylim(6.05, 7.65)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1)

    # --- Panel B: Feature Importances (Improved GBR vs Random Forest) ---
    y_pos = np.arange(len(imp))
    h = 0.38
    ax2.barh(
        y_pos + h / 2, imp["gbr_importance"] * 100.0, height=h,
        color=NAVY, alpha=0.92, label=f"Improved GBR (Depth 2, n={int(sel_n)})",
    )
    ax2.barh(
        y_pos - h / 2, imp["rf_importance"] * 100.0, height=h,
        color=STEEL, alpha=0.65, label="Random Forest (Depth 5)",
    )
    for i, val in enumerate(imp["gbr_importance"] * 100.0):
        ax2.text(val + 0.35, y_pos[i] + h / 2, f"{val:.1f}%", va="center", fontsize=8.2, color=NAVY)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(imp["label"], fontsize=9.0)
    ax2.set_xlim(0, 28.5)
    ax2.set_title("B. Mean Out-of-Sample Feature Importance (%)", pad=10)
    ax2.set_xlabel("Relative Split Variance Reduction (%)")
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    plt.tight_layout(pad=1.6)
    plt.savefig(
        os.path.join(fig_dir, "fig2_hyperparameter_and_importance.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


def build_fig3_wealth_and_drawdown(proc_dir: str, fig_dir: str) -> None:
    oos = pd.read_csv(os.path.join(proc_dir, "oos_monthly_returns_2024_2026.csv"))
    plot_dates = pd.concat(
        [
            pd.Series([pd.to_datetime(oos["rebalance_date"].iloc[0])]),
            pd.to_datetime(oos["realized_end_date"]),
        ],
        ignore_index=True,
    )

    series_spec = [
        ("Improved GBR (Tuned, Expanding)", "wealth", "Improved GBR (Gross)", NAVY, "--", 1.7),
        ("Improved GBR (Tuned, Expanding)", "net_wealth", "Improved GBR (Net 10 bps)", NAVY, "-", 2.4),
        ("Random Forest (200 Trees, Expanding)", "net_wealth", "Random Forest (Net 10 bps)", TEAL, "-", 1.8),
        ("Class 1 Adjusted (R Design)", "net_wealth", "Class 1 Adjusted R (Net 10 bps)", PURPLE, "-.", 1.9),
        ("Single Tree (Depth 3, Expanding)", "net_wealth", "Single Tree (Net 10 bps)", AMBER, "-", 1.7),
        ("SPY Benchmark", "net_wealth", "S&P 500 Benchmark (SPY)", SLATE, "--", 1.9),
        ("Equal-Weight (1/N)", "net_wealth", "Equal-Weight 1/N (Net)", GRAY, "-.", 1.5),
    ]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.8, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    for col, w_suffix, label, color, ls, lw in series_spec:
        w_vals = np.concatenate([[100.0], oos[f"{col}_{w_suffix}"].to_numpy() / 1000.0])
        end_w = w_vals[-1]
        ax1.plot(
            plot_dates, w_vals,
            color=color, ls=ls, lw=lw, label=f"{label} (${end_w:.1f}k)",
        )
        if w_suffix == "net_wealth":
            dd_vals = np.concatenate([[0.0], oos[f"{col}_net_dd"].to_numpy()])
            ax2.plot(
                plot_dates, dd_vals,
                color=color, ls=ls, lw=max(lw - 0.2, 1.4), label=label,
            )

    ax1.axhline(100.0, color="#aaaaaa", lw=0.9, ls=":")
    ax1.set_title(
        "A. Out-of-Sample Growth of $100,000 (Uniform Net 10 bps, 2024-01-02 to 2026-10-16)", pad=10
    )
    ax1.set_ylabel("Portfolio Value ($ Thousands)")
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0fk"))
    ax1.grid(True)
    ax1.legend(
        loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.93, fontsize=8.1
    )

    ax2.axhline(0.0, color="#666666", lw=0.9)
    ax2.set_title("B. Out-of-Sample Net Underwater Drawdown (%)", pad=8)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Realized 20-Trading-Day Period End Date (35 Non-Overlapping Periods)")
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True)

    plt.tight_layout(pad=1.5)
    plt.savefig(
        os.path.join(fig_dir, "fig3_cumulative_returns_and_drawdown.png"),
        dpi=300, bbox_inches="tight",
    )
    plt.close()


def build_fig4_capm_and_ic(proc_dir: str, fig_dir: str) -> None:
    oos = pd.read_csv(os.path.join(proc_dir, "oos_monthly_returns_2024_2026.csv"))
    dates = pd.to_datetime(oos["realized_end_date"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

    # --- Panel A: Period-by-Period Spearman Rank IC ---
    x_idx = np.arange(len(oos))
    w = 0.38
    ic_imp = oos["Improved GBR (Tuned, Expanding)_ic"]
    ic_c1 = oos["Class 1 Adjusted (R Design)_ic"]

    ax1.bar(
        x_idx - w / 2, ic_c1, width=w, color=PURPLE, alpha=0.78,
        label=f"Class 1 Adjusted R Design (Mean IC = {ic_c1.mean():+.4f})",
    )
    ax1.bar(
        x_idx + w / 2, ic_imp, width=w, color=NAVY, alpha=0.88,
        label=f"Improved GBR Class 21 (Mean IC = {ic_imp.mean():+.4f})",
    )
    ax1.axhline(0.0, color="#333333", lw=1.0)
    ax1.axhline(ic_imp.mean(), color=NAVY, lw=1.4, ls="--")
    ax1.axhline(ic_c1.mean(), color=PURPLE, lw=1.2, ls=":")

    tick_idx = np.arange(0, len(oos), 6)
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([dates.iloc[i].strftime("%Y-%m") for i in tick_idx], rotation=0)
    ax1.set_title("A. Cross-Sectional Spearman Rank IC by Period", pad=10)
    ax1.set_xlabel("Period Realized End Date")
    ax1.set_ylabel("Spearman Rank Correlation (IC)")
    ax1.set_ylim(-0.72, 0.78)
    ax1.grid(True, axis="y")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.3,
    )

    # --- Panel B: CAPM Regression (Uniform Net 20-Day Excess Returns, 12.6/yr) ---
    periods_per_year = 252.0 / 20.0
    rf_per = (1.0 + 0.04) ** (1.0 / periods_per_year) - 1.0
    ex_spy = (oos["SPY Benchmark_net"] - rf_per) * 100.0
    ex_imp = (oos["Improved GBR (Tuned, Expanding)_net"] - rf_per) * 100.0
    ex_c1 = (oos["Class 1 Adjusted (R Design)_net"] - rf_per) * 100.0
    ex_rf = (oos["Random Forest (200 Trees, Expanding)_net"] - rf_per) * 100.0

    ax2.scatter(ex_spy, ex_imp, color=NAVY, alpha=0.75, s=44, edgecolors="white", linewidth=0.5)
    ax2.scatter(ex_spy, ex_c1, color=PURPLE, alpha=0.70, s=40, marker="s", edgecolors="white", linewidth=0.5)
    ax2.scatter(ex_spy, ex_rf, color=TEAL, alpha=0.65, s=38, marker="^", edgecolors="white", linewidth=0.5)

    x_line = np.linspace(ex_spy.min() - 0.5, ex_spy.max() + 0.5, 100)
    b_imp, a_imp = np.polyfit(ex_spy, ex_imp, 1)
    b_c1, a_c1 = np.polyfit(ex_spy, ex_c1, 1)
    b_rf, a_rf = np.polyfit(ex_spy, ex_rf, 1)

    ax2.plot(
        x_line, a_imp + b_imp * x_line, color=NAVY, lw=2.2,
        label=f"Improved GBR (Net): Beta={b_imp:.2f}, Ann Alpha={a_imp*periods_per_year:+.2f}%",
    )
    ax2.plot(
        x_line, a_c1 + b_c1 * x_line, color=PURPLE, lw=1.9, ls="-.",
        label=f"Class 1 Adjusted R (Net): Beta={b_c1:.2f}, Ann Alpha={a_c1*periods_per_year:+.2f}%",
    )
    ax2.plot(
        x_line, a_rf + b_rf * x_line, color=TEAL, lw=1.7, ls="--",
        label=f"Random Forest (Net): Beta={b_rf:.2f}, Ann Alpha={a_rf*periods_per_year:+.2f}%",
    )
    ax2.plot(x_line, x_line, color=SLATE, lw=1.2, ls=":", label="SPY Market Line (Beta=1.00)")

    ax2.axhline(0.0, color="#cccccc", lw=0.8)
    ax2.axvline(0.0, color="#cccccc", lw=0.8)
    ax2.set_title("B. CAPM Net Excess Return Exposure (12.6 Periods/Yr)", pad=10)
    ax2.set_xlabel("SPY 20-Day Excess Return (%)")
    ax2.set_ylabel("Strategy Net 20-Day Excess Return (%)")
    ax2.grid(True)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.3,
    )

    plt.tight_layout(pad=1.6)
    plt.savefig(os.path.join(fig_dir, "fig4_capm_and_rank_ic.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    base_dir = _SCRIPT_BASE
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    fig_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    setup_matplotlib_style()
    build_fig1_classroom(raw_dir, proc_dir, fig_dir)
    build_fig2_tuning_and_importance(proc_dir, fig_dir)
    build_fig3_wealth_and_drawdown(proc_dir, fig_dir)
    build_fig4_capm_and_ic(proc_dir, fig_dir)
    print("Generated all 4 PNG figures in results/figures/.")


if __name__ == "__main__":
    main()
