#!/usr/bin/env python3
"""
02_build_figures.py
Generates publication-quality static figures (PNG) and interactive widgets (HTML)
for Blog Post 8.
Fixes applied:
- Fig 2: Repositioned text box to the clean left margin (expanded xlim to 42.0-58.5) so it never overlaps histogram bars.
- Fig 3: Moved horizontal legend to the BOTTOM of the chart (centered below x-axis), leaving the top exclusively for the title and dropdown menu. This completely eliminates any horizontal collision between the dropdown selector and the legend!
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import lognorm
import plotly.graph_objects as go

def setup_matplotlib_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "grid.color": "#ebebeb",
        "grid.linestyle": "--",
        "grid.alpha": 0.7
    })

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_raw = os.path.join(base_dir, "data", "raw")
    data_proc = os.path.join(base_dir, "data", "processed")
    fig_dir = os.path.join(base_dir, "results", "figures")
    tbl_dir = os.path.join(base_dir, "results", "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tbl_dir, exist_ok=True)

    setup_matplotlib_style()

    # Load pre-simulated datasets
    df_sample = pd.read_csv(os.path.join(data_raw, "observed_salaries.csv"))
    df_boot = pd.read_csv(os.path.join(data_proc, "single_sample_bootstrap_means.csv"))
    df_caterpillar = pd.read_csv(os.path.join(data_proc, "caterpillar_sample100.csv"))
    df_multiview = pd.read_csv(os.path.join(data_proc, "interactive_caterpillar_multiview.csv"))
    df_null = pd.read_csv(os.path.join(data_proc, "null_distribution_10000.csv"))
    df_summary = pd.read_csv(os.path.join(data_proc, "simulation_parameters_summary.csv")).iloc[0]

    mu_true = df_summary["mu_true"]
    sigma_true = df_summary["sigma_true"]
    sample_mean = df_summary["sample_mean"]
    ci_lower = df_summary["boot_ci_lower"]
    ci_upper = df_summary["boot_ci_upper"]
    mu_null = df_summary["mu_null"]
    crit_lower = df_summary["crit_lower"]
    crit_upper = df_summary["crit_upper"]
    p_value = df_summary["empirical_p_value"]

    # -------------------------------------------------------------
    # Figure 1: True Population PDF vs. Single Observed Sample (n=100)
    # -------------------------------------------------------------
    var_ratio = (sigma_true / mu_true) ** 2
    s_log = np.sqrt(np.log(1 + var_ratio))
    scale_log = np.exp(np.log(mu_true) - 0.5 * (s_log ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=False)

    x_grid = np.linspace(10, 115, 500)
    pdf_curve = lognorm.pdf(x_grid, s=s_log, scale=scale_log)
    ax1.plot(x_grid, pdf_curve, color="#011F5B", lw=2.5, label="True Density")
    ax1.axvline(mu_true, color="#990000", lw=2, linestyle="--", label=r"True Mean $\mu = \$50\text{k}$")
    ax1.fill_between(x_grid, pdf_curve, color="#011F5B", alpha=0.12)
    ax1.set_title("Theoretical Population DGP (Lognormal)")
    ax1.set_xlabel("Starting Salary ($k)")
    ax1.set_ylabel("Probability Density")
    ax1.set_xlim(10, 115)
    ax1.set_ylim(0, 0.035)
    ax1.grid(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

    ax2.hist(df_sample["salary_k"], bins=18, density=True, color="#3470a3", edgecolor="white", alpha=0.75, label="Observed Sample (n=100)")
    ax2.plot(x_grid, pdf_curve, color="#011F5B", lw=1.5, linestyle=":", alpha=0.8, label="True DGP Contour")
    ax2.axvline(sample_mean, color="#d95f02", lw=2, linestyle="-", label=f"Sample Mean $\\bar{{Y}} = \\${sample_mean:.2f}\\text{{k}}$")
    ax2.axvline(mu_true, color="#990000", lw=1.8, linestyle="--", label=r"True $\mu = \$50\text{k}$")
    ax2.set_title("Single Empirical Draw (n=100)")
    ax2.set_xlabel("Starting Salary ($k)")
    ax2.set_ylabel("Probability Density")
    ax2.set_xlim(10, 125)
    ax2.set_ylim(0, 0.042)
    ax2.grid(True)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

    fig1_path = os.path.join(fig_dir, "fig1_population_vs_sample.png")
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Fig 1] Saved: {fig1_path}")

    # -------------------------------------------------------------
    # Figure 2: Bootstrap Distribution of Sample Mean (B=2,000)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    boot_vals = df_boot["bootstrap_mean"].values

    counts, bins, patches = ax.hist(boot_vals, bins=35, density=True, edgecolor="white", color="#6baed6", alpha=0.6)
    
    for bin_left, bin_right, patch in zip(bins[:-1], bins[1:], patches):
        if bin_right <= ci_lower or bin_left >= ci_upper:
            patch.set_facecolor("#e6550d")
            patch.set_alpha(0.7)
        else:
            patch.set_facecolor("#2b7bba")
            patch.set_alpha(0.75)

    ax.axvline(ci_lower, color="#e6550d", lw=2, linestyle="--", label=f"2.5% Cutoff: ${ci_lower:.2f}k")
    ax.axvline(ci_upper, color="#e6550d", lw=2, linestyle="--", label=f"97.5% Cutoff: ${ci_upper:.2f}k")
    ax.axvline(sample_mean, color="#011F5B", lw=2.2, linestyle="-", label=f"Sample Mean: ${sample_mean:.2f}k")
    ax.axvline(mu_true, color="#2ca02c", lw=2, linestyle=":", label=r"True $\mu$: $" + f"{mu_true:.2f}k$")

    ax.set_title("Bootstrap Sampling Distribution of Mean Salary (B = 2,000 Replications)")
    ax.set_xlabel("Resampled Bootstrap Mean Salary ($k)")
    ax.set_ylabel("Empirical Density")
    ax.set_xlim(42.0, 58.5)
    ax.set_ylim(0, 0.30)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

    ci_width = ci_upper - ci_lower
    ax.text(0.04, 0.88,
            f"95% Percentile CI:\n[${ci_lower:.2f}k, ${ci_upper:.2f}k]\nWidth = ${ci_width:.2f}k",
            transform=ax.transAxes,
            fontsize=9.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#2b7bba", lw=1.2, alpha=0.95))

    fig2_path = os.path.join(fig_dir, "fig2_bootstrap_distribution.png")
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Fig 2] Saved with clean non-overlapping text box: {fig2_path}")

    # -------------------------------------------------------------
    # Figure 3: Caterpillar Plot (Static Fallback & Interactive Multi-View Plotly)
    # Legend placed at the BOTTOM to completely prevent collision with top dropdown!
    # -------------------------------------------------------------
    # Static fallback
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.axhline(mu_true, color="#011F5B", lw=2, linestyle="--", zorder=5, label=r"True Mean $\mu_0 = \$" + f"{mu_true:.1f}k$")

    for _, row in df_caterpillar.iterrows():
        sid = int(row["sample_id"])
        low, up, mean_val = row["ci_lower"], row["ci_upper"], row["sample_mean"]
        color = "#2b7bba" if row["covered"] else "#de2d26"
        lw = 1.2 if row["covered"] else 2.2
        ax.plot([sid, sid], [low, up], color=color, lw=lw, alpha=0.85)
        ax.scatter(sid, mean_val, color=color, s=8, zorder=4)

    ax.plot([], [], color="#2b7bba", lw=2, label=r"Interval Covers $\mu_0$ (True)")
    ax.plot([], [], color="#de2d26", lw=2.5, label=r"Interval Misses $\mu_0$ (False)")

    ax.set_title("Monte Carlo Coverage: First 100 Realizations of 95% Confidence Intervals")
    ax.set_xlabel("Simulation Sample Index (1 to 100)")
    ax.set_ylabel("Constructed Confidence Interval ($k)")
    ax.set_xlim(0, 101)
    ax.set_ylim(43.0, 59.5)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5)

    fig3_path = os.path.join(fig_dir, "fig3_caterpillar_static.png")
    plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Fig 3] Saved Static: {fig3_path}")

    # Interactive Multi-View Plotly Widget
    view_keys = ["95_n100", "90_n100", "99_n100", "95_n30", "95_n300"]
    # Pre-calculate actual miss counts for each view
    miss_counts = {}
    for vkey in view_keys:
        sub = df_multiview[df_multiview["view"] == vkey]
        miss_counts[vkey] = int((~sub["covered"]).sum())

    button_labels = [
        f"Baseline: 95% CI (n = 100, {miss_counts['95_n100']} Miss)",
        f"Vary Confidence: 90% CI (Tighter, {miss_counts['90_n100']} Miss)",
        f"Vary Confidence: 99% CI (Wider, {miss_counts['99_n100']} Miss)",
        f"Vary Sample Size: n = 30 (Small, {miss_counts['95_n30']} Miss)",
        f"Vary Sample Size: n = 300 (Large, {miss_counts['95_n300']} Miss)"
    ]

    title_labels = [
        f"Interactive CI Coverage: Baseline 95% Confidence (n = 100, {miss_counts['95_n100']} Misses)",
        f"Interactive CI Coverage: 90% Confidence Level (Tighter Bounds, {miss_counts['90_n100']} Misses)",
        f"Interactive CI Coverage: 99% Confidence Level (Wider Bounds, {miss_counts['99_n100']} Misses)",
        f"Interactive CI Coverage: Small Sample (n = 30, Wide Intervals, {miss_counts['95_n30']} Misses)",
        f"Interactive CI Coverage: Large Sample (n = 300, Narrow Intervals, {miss_counts['95_n300']} Misses)"
    ]

    p_cat = go.Figure()

    # Trace 0: Reference line (always visible)
    p_cat.add_trace(go.Scatter(
        x=[0, 101],
        y=[mu_true, mu_true],
        mode="lines",
        name=f"True Mean μ = ${mu_true:.1f}k",
        line=dict(color="#011F5B", width=2.5, dash="dash"),
        hoverinfo="name"
    ))

    # Add 3 traces per view: covered_lines, missed_lines, points
    for idx, vkey in enumerate(view_keys):
        sub_df = df_multiview[df_multiview["view"] == vkey]
        cov_x, cov_y = [], []
        mis_x, mis_y = [], []
        scat_x, scat_y, scat_cols, hover_txt = [], [], [], []

        for _, row in sub_df.iterrows():
            sid = int(row["sample_id"])
            low, up, m_val = row["ci_lower"], row["ci_upper"], row["sample_mean"]
            covered = row["covered"]
            col = "#2b7bba" if covered else "#de2d26"
            status = "Covered" if covered else "MISSED"

            if covered:
                cov_x.extend([sid, sid, None])
                cov_y.extend([low, up, None])
            else:
                mis_x.extend([sid, sid, None])
                mis_y.extend([low, up, None])

            scat_x.append(sid)
            scat_y.append(m_val)
            scat_cols.append(col)
            hover_txt.append(
                f"<b>Sample #{sid}</b><br>"
                f"Setting: {button_labels[idx]}<br>"
                f"Sample Mean: ${m_val:.2f}k<br>"
                f"CI: [${low:.2f}k, ${up:.2f}k]<br>"
                f"Status: <b>{status}</b>"
            )

        is_visible = (idx == 0)

        p_cat.add_trace(go.Scatter(
            x=cov_x, y=cov_y,
            mode="lines",
            name="Covers μ (True)",
            line=dict(color="#2b7bba", width=1.5),
            hoverinfo="skip",
            visible=is_visible
        ))
        p_cat.add_trace(go.Scatter(
            x=mis_x, y=mis_y,
            mode="lines",
            name="Misses μ (False)",
            line=dict(color="#de2d26", width=2.8),
            hoverinfo="skip",
            visible=is_visible
        ))
        p_cat.add_trace(go.Scatter(
            x=scat_x, y=scat_y,
            mode="markers",
            name="Sample Mean",
            marker=dict(color=scat_cols, size=6),
            text=hover_txt,
            hoverinfo="text",
            visible=is_visible
        ))

    # Build buttons that update visibility and update title text
    buttons = []
    total_views = len(view_keys)
    for i in range(total_views):
        vis = [True] + [False] * (total_views * 3)
        vis[1 + i * 3] = True
        vis[2 + i * 3] = True
        vis[3 + i * 3] = True

        buttons.append(dict(
            label=button_labels[i],
            method="update",
            args=[
                {"visible": vis},
                {"title.text": title_labels[i]}
            ]
        ))

    # Master Layout:
    # Top: Container Title (y=0.965) + Dropdown Menu (y=1.14 on paper)
    # Bottom: Legend placed at y=-0.22 (centered), completely away from dropdown!
    p_cat.update_layout(
        title=dict(
            text=title_labels[0],
            x=0.02,
            y=0.965,
            xref="container",
            yref="container",
            xanchor="left",
            yanchor="top",
            font=dict(size=13.5, color="#011F5B", family="sans-serif")
        ),
        updatemenus=[dict(
            active=0,
            buttons=buttons,
            x=0.02,
            xanchor="left",
            y=1.14,
            yanchor="top",
            bgcolor="#ffffff",
            bordercolor="#2b7bba",
            borderwidth=1.5,
            font=dict(size=11, color="#011F5B")
        )],
        xaxis_title="Simulation Sample Index (1 to 100)",
        yaxis_title="Estimated Salary Interval ($k)",
        template="plotly_white",
        height=540,
        margin=dict(l=55, r=30, t=115, b=85),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5)
        )
    )

    fig3_html = os.path.join(fig_dir, "view_caterpillar_interactive.html")
    p_cat.write_html(fig3_html, include_plotlyjs=True)
    print(f"[Fig 3] Saved Non-Overlapping Interactive Plotly: {fig3_html}")

    # -------------------------------------------------------------
    # Figure 4: Null Distribution Simulation, Rejection Regions, & p-value
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    null_vals = df_null["null_sample_mean"].values

    counts, bins, patches = ax.hist(null_vals, bins=45, density=True, edgecolor="white", color="#9ecae1", alpha=0.55)

    for bin_left, bin_right, patch in zip(bins[:-1], bins[1:], patches):
        bin_center = 0.5 * (bin_left + bin_right)
        if bin_center <= crit_lower or bin_center >= crit_upper:
            patch.set_facecolor("#cb181d")
            patch.set_alpha(0.65)
        else:
            patch.set_facecolor("#3182bd")
            patch.set_alpha(0.55)

    ax.axvline(mu_null, color="#011F5B", lw=2, linestyle="--", label=f"Null Mean $H_0: \\mu = \\${mu_null:.1f}\\text{{k}}$")
    ax.axvline(crit_lower, color="#cb181d", lw=1.8, linestyle=":", label=f"Lower Cutoff (α=0.05): ${crit_lower:.2f}k")
    ax.axvline(crit_upper, color="#cb181d", lw=1.8, linestyle=":", label=f"Upper Cutoff (α=0.05): ${crit_upper:.2f}k")
    ax.axvline(sample_mean, color="#252525", lw=2.2, linestyle="-", label=f"Observed $\\bar{{Y}}_{{obs}} = \\${sample_mean:.2f}k$")

    ax.set_title("Simulated Sampling Distribution of the Test Statistic Under $H_0: \\mu = 48.0$")
    ax.set_xlabel("Sample Mean Salary under Null Hypothesis ($k)")
    ax.set_ylabel("Null Probability Density")
    ax.set_xlim(42.5, 55.5)
    ax.set_ylim(0, 0.32)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

    ax.annotate(f"Observed $\\bar{{Y}}_{{obs}} = \\${sample_mean:.2f}k$\nEmpirical p-value = {p_value:.4f}\n(Reject $H_0$ at $\\alpha=0.05$)",
                xy=(sample_mean, 0.12),
                xytext=(sample_mean + 0.9, 0.20),
                arrowprops=dict(facecolor="#cb181d", edgecolor="#cb181d", arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5f0", edgecolor="#cb181d", alpha=0.9),
                fontsize=9.2)

    fig4_path = os.path.join(fig_dir, "fig4_null_hypothesis_distribution.png")
    plt.savefig(fig4_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Fig 4] Saved: {fig4_path}")

    # -------------------------------------------------------------
    # Tables Generation
    # -------------------------------------------------------------
    t1 = pd.DataFrame({
        "Metric": ["Distribution Family", "Mean (\\$k)", "Std. Deviation (\\$k)", "Median (\\$k)", "Interquartile Range (\\$k)", "Sample Size (n)"],
        "True Population (DGP)": ["Lognormal", f"${mu_true:.2f}", f"${sigma_true:.2f}", f"${lognorm.median(s=s_log, scale=scale_log):.2f}", f"${lognorm.ppf(0.75, s=s_log, scale=scale_log) - lognorm.ppf(0.25, s=s_log, scale=scale_log):.2f}", "∞ (Theoretical)"],
        "Observed Sample": ["Empirical Sample", f"${sample_mean:.2f}", f"${df_summary['sample_sd']:.2f}", f"${df_sample['salary_k'].median():.2f}", f"${df_sample['salary_k'].quantile(0.75) - df_sample['salary_k'].quantile(0.25):.2f}", f"{int(df_summary['n_sample'])}"]
    })
    t1.to_csv(os.path.join(tbl_dir, "table1_descriptive_stats.csv"), index=False)

    t2 = pd.DataFrame({
        "Procedure / Concept": [
            "Single-Sample Bootstrap Percentile CI",
            "Monte Carlo Empirical Coverage Rate (95% CI)",
            "Monte Carlo Empirical Coverage Rate (90% CI)",
            "Monte Carlo Empirical Coverage Rate (99% CI)",
            "Null Hypothesis Test (H0: mu = 48.0k)",
            "Critical Values for Two-Sided Test (alpha = 0.05)"
        ],
        "Theoretical / Nominal Benchmark": [
            "Nominal 95% Confidence",
            "Nominal 95.00%",
            "Nominal 90.00%",
            "Nominal 99.00%",
            "alpha = 0.05 Level of Significance",
            "Central 95% Under H0 (Distance-Based)"
        ],
        "Simulation-Based Finding": [
            f"[${ci_lower:.2f}k, ${ci_upper:.2f}k] (Captures mu=50)",
            f"{df_summary['empirical_coverage']*100:.2f}% (M=1,000 universes)",
            f"{df_summary['empirical_coverage_90']*100:.2f}% (M=1,000 universes)",
            f"{df_summary['empirical_coverage_99']*100:.2f}% (M=1,000 universes)",
            f"Observed = ${sample_mean:.2f}k, p-value = {p_value:.4f}",
            f"[${crit_lower:.2f}k, ${crit_upper:.2f}k]"
        ],
        "Statistical Interpretation": [
            "Accounts for population skewness without normality assumption",
            "Consistent with nominal 95% coverage target over repeated draws",
            "Tighter bounds trade lower coverage for narrower estimation",
            "Wider bounds capture parameter across nearly all universes",
            "Rejects H0: observed statistic falls in the upper rejection region",
            "Boundary cutoffs defining the 5% rejection region"
        ]
    })
    t2.to_csv(os.path.join(tbl_dir, "table2_inference_summary.csv"), index=False)
    print("All figures and tables built successfully!")

if __name__ == "__main__":
    main()
