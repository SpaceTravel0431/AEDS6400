"""
simulation.py
=============
Standalone replication code for Blog Post 1: The P-Value.
Generates:
1. Figure 1: Null distribution with shaded rejection tails and observed test statistic
2. Figure 2: Monte Carlo simulation showing p-value shrinking with sample size while effect size remains constant
3. Tables and derived datasets
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

def generate_null_distribution_plot(output_dir: Path):
    """Generates Figure 1: The Null Distribution and P-Value Tail Area."""
    x = np.linspace(-4, 4, 1000)
    y = stats.norm.pdf(x, 0, 1)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.plot(x, y, color='steelblue', linewidth=2, label='Null distribution (no real effect)')

    # Shade the two tails beyond +/-1.96 (the classic 5% rejection region)
    x_left = x[x <= -1.96]
    x_right = x[x >= 1.96]
    ax.fill_between(x_left, stats.norm.pdf(x_left), color='crimson', alpha=0.5,
                    label='Extreme results (p < 0.05 region)')
    ax.fill_between(x_right, stats.norm.pdf(x_right), color='crimson', alpha=0.5)

    # Mark an observed test statistic
    obs = 2.2
    ax.axvline(obs, color='black', linestyle='--', linewidth=1.5)
    ax.annotate(f'Observed result\n(t = {obs})', xy=(obs, 0.05),
                xytext=(obs + 0.4, 0.15),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=10)

    ax.set_title('The p-value is the shaded tail area beyond the observed result',
                 fontsize=13)
    ax.set_xlabel('Test statistic (e.g., difference from zero)')
    ax.set_ylabel('Probability density')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_yticks([])
    plt.tight_layout()
    
    png_path = output_dir / "fig1_null_distribution.png"
    pdf_path = output_dir / "fig1_null_distribution.pdf"
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.close()
    print(f"Generated: {png_path} and {pdf_path}")


def run_sample_size_simulation(data_dir: Path, fig_dir: Path, tbl_dir: Path):
    """Generates Figure 2 and simulation results across sample sizes."""
    np.random.seed(13)
    effect = 0.1          # tiny, fixed true effect
    sample_sizes = [100, 1000, 10000, 100000]

    p_values = []
    effect_sizes = []

    for n in sample_sizes:
        group_a = np.random.normal(0, 1, n)
        group_b = np.random.normal(effect, 1, n)
        t_stat, p_val = stats.ttest_ind(group_b, group_a)
        cohens_d = group_b.mean() - group_a.mean()  # pooled SD ~ 1
        p_values.append(p_val)
        effect_sizes.append(cohens_d)

    # Save data
    df = pd.DataFrame({
        "Sample size": sample_sizes,
        "p-value": [f"{p:.5f}" for p in p_values],
        "Observed effect size": [f"{d:.3f}" for d in effect_sizes],
    })
    data_csv = data_dir / "simulation_results.csv"
    tbl_csv = tbl_dir / "tbl_simulation.csv"
    df.to_csv(data_csv, index=False)
    df.to_csv(tbl_csv, index=False)
    print(f"Saved: {data_csv} and {tbl_csv}")

    # Generate Figure 2
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)

    color_p = 'crimson'
    ax1.set_xlabel('Sample size (per group)')
    ax1.set_ylabel('p-value', color=color_p)
    ax1.plot(sample_sizes, p_values, 'o-', color=color_p, linewidth=2, markersize=8,
             label='p-value')
    ax1.tick_params(axis='y', labelcolor=color_p)
    ax1.axhline(0.05, color='gray', linestyle=':', linewidth=1.5,
                label='p = 0.05 threshold')
    ax1.set_xscale('log')
    ax1.set_xticks(sample_sizes)
    ax1.set_xticklabels(sample_sizes)

    ax2 = ax1.twinx()
    color_d = 'steelblue'
    ax2.set_ylabel('Observed effect size (Cohen\'s d)', color=color_d)
    ax2.plot(sample_sizes, effect_sizes, 's--', color=color_d, linewidth=2,
             markersize=8, label='Effect size')
    ax2.tick_params(axis='y', labelcolor=color_d)
    ax2.set_ylim(0, 0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=9)

    plt.title('As sample size grows, p-value shrinks — but the effect size stays tiny')
    plt.tight_layout()

    fig_png = fig_dir / "fig2_simulation.png"
    fig_pdf = fig_dir / "fig2_simulation.pdf"
    plt.savefig(fig_png, dpi=300)
    plt.savefig(fig_pdf)
    plt.close()
    print(f"Generated: {fig_png} and {fig_pdf}")


def calculate_coin_toss():
    """Calculates exact binomial p-values for the 100 coin tosses example."""
    n = 100
    p = 0.5
    k = 60
    p_one_sided = stats.binom.sf(k - 1, n, p)
    p_two_sided = stats.binom.sf(k - 1, n, p) + stats.binom.cdf(n - k, n, p)
    print("\n--- Coin Toss Exact Calculation (n=100, k=60, p=0.5) ---")
    print(f"One-sided p-value: P(K >= 60 | H0) = {p_one_sided:.5f} ({p_one_sided*100:.2f}%)")
    print(f"Two-sided p-value: P(|K - 50| >= 10 | H0) = {p_two_sided:.5f} ({p_two_sided*100:.2f}%)")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    data_dir = base / "data"
    fig_dir = base / "results" / "figures"
    tbl_dir = base / "results" / "tables"
    
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)
    
    generate_null_distribution_plot(fig_dir)
    run_sample_size_simulation(data_dir, fig_dir, tbl_dir)
    calculate_coin_toss()
