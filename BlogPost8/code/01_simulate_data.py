#!/usr/bin/env python3
"""
01_simulate_data.py
Replication script for Blog Post 8:
Generates the synthetic DGP, draws empirical sample, conducts bootstrap,
runs Monte Carlo coverage simulation, generates multi-view interactive variations
(varying confidence level 90/95/99% and sample size n=30/100/300), and simulates the null hypothesis.
"""

import os
import numpy as np
import pandas as pd

def compute_bootstrap_ci(sample, B, alpha, rng=None):
    n = len(sample)
    if rng is None:
        rng = np.random.default_rng(len(sample) + int(alpha * 1000) + 42)
    boot_indices = rng.choice(n, size=(B, n), replace=True)
    boot_means = sample[boot_indices].mean(axis=1)
    low, up = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(up)

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    # 1. True Population Data Generating Process (DGP)
    mu_true = 50.0
    sigma_true = 15.0
    var_ratio = (sigma_true / mu_true) ** 2
    sigma_log = np.sqrt(np.log(1 + var_ratio))
    mu_log = np.log(mu_true) - 0.5 * (sigma_log ** 2)

    rng = np.random.default_rng(2026)

    # 2. Draw a single empirical sample (n = 100)
    n_sample = 100
    observed_sample = rng.lognormal(mean=mu_log, sigma=sigma_log, size=n_sample)
    sample_mean = float(observed_sample.mean())
    sample_sd = float(observed_sample.std(ddof=1))
    sample_se = sample_sd / np.sqrt(n_sample)

    df_sample = pd.DataFrame({
        "id": np.arange(1, n_sample + 1),
        "salary_k": np.round(observed_sample, 2)
    })
    raw_csv = os.path.join(raw_dir, "observed_salaries.csv")
    df_sample.to_csv(raw_csv, index=False)
    print(f"[1/5] Observed sample drawn: n={n_sample}, Mean=${sample_mean:.2f}k, SD=${sample_sd:.2f}k")

    # 3. Nonparametric Bootstrap on the single empirical sample
    B_boot = 2000
    boot_indices = rng.choice(n_sample, size=(B_boot, n_sample), replace=True)
    boot_means = observed_sample[boot_indices].mean(axis=1)
    ci_lower, ci_upper = np.quantile(boot_means, [0.025, 0.975])

    df_boot = pd.DataFrame({
        "replication": np.arange(1, B_boot + 1),
        "bootstrap_mean": np.round(boot_means, 4)
    })
    boot_csv = os.path.join(proc_dir, "single_sample_bootstrap_means.csv")
    df_boot.to_csv(boot_csv, index=False)
    print(f"[2/5] Bootstrap completed: B={B_boot}, 95% Percentile CI: [${ci_lower:.2f}k, ${ci_upper:.2f}k]")

    # 4. Monte Carlo Coverage Simulation (M = 1,000, n = 100)
    M_sim = 1000
    B_inner = 1000
    mc_means = np.empty(M_sim)
    mc_ci_lower_95 = np.empty(M_sim)
    mc_ci_upper_95 = np.empty(M_sim)
    mc_ci_lower_90 = np.empty(M_sim)
    mc_ci_upper_90 = np.empty(M_sim)
    mc_ci_lower_99 = np.empty(M_sim)
    mc_ci_upper_99 = np.empty(M_sim)
    mc_covered_95 = np.empty(M_sim, dtype=bool)

    # Keep the first 100 samples stored for multi-view interactive caterpillar
    first_100_samples = []

    print(f"[3/5] Running Monte Carlo simulation (M={M_sim}, B_inner={B_inner})...")
    for m in range(M_sim):
        sample_m = rng.lognormal(mean=mu_log, sigma=sigma_log, size=n_sample)
        mc_means[m] = sample_m.mean()
        if m < 100:
            first_100_samples.append(sample_m)

        # Inner bootstrap for sample m
        inner_idx = rng.choice(n_sample, size=(B_inner, n_sample), replace=True)
        in_means = sample_m[inner_idx].mean(axis=1)
        
        l95, u95 = np.quantile(in_means, [0.025, 0.975])
        l90, u90 = np.quantile(in_means, [0.05, 0.95])
        l99, u99 = np.quantile(in_means, [0.005, 0.995])

        mc_ci_lower_95[m], mc_ci_upper_95[m] = l95, u95
        mc_ci_lower_90[m], mc_ci_upper_90[m] = l90, u90
        mc_ci_lower_99[m], mc_ci_upper_99[m] = l99, u99
        mc_covered_95[m] = (l95 <= mu_true <= u95)

    empirical_coverage_95 = float(np.mean(mc_covered_95))
    empirical_coverage_90 = float(np.mean((mc_ci_lower_90 <= mu_true) & (mu_true <= mc_ci_upper_90)))
    empirical_coverage_99 = float(np.mean((mc_ci_lower_99 <= mu_true) & (mu_true <= mc_ci_upper_99)))

    print(f"      Coverage Rate (95% CI): {empirical_coverage_95 * 100:.2f}%")
    print(f"      Coverage Rate (90% CI): {empirical_coverage_90 * 100:.2f}%")
    print(f"      Coverage Rate (99% CI): {empirical_coverage_99 * 100:.2f}%")

    df_mc = pd.DataFrame({
        "sample_id": np.arange(1, M_sim + 1),
        "sample_mean": np.round(mc_means, 3),
        "ci_lower": np.round(mc_ci_lower_95, 3),
        "ci_upper": np.round(mc_ci_upper_95, 3),
        "covered": mc_covered_95
    })
    df_mc.to_csv(os.path.join(proc_dir, "coverage_simulation_all_1000.csv"), index=False)

    # 5. Multi-View Interactive Variations (Varying Confidence Level & Sample Size)
    # We construct 5 views for the 100 caterpillar intervals:
    # View 1: 95% CI, n = 100 (Baseline)
    # View 2: 90% CI, n = 100 (Vary Confidence Level)
    # View 3: 99% CI, n = 100 (Vary Confidence Level)
    # View 4: 95% CI, n = 30  (Vary Sample Size: Small)
    # View 5: 95% CI, n = 300 (Vary Sample Size: Large)

    multiview_records = []
    # 5a. Views 1-3 from existing first 100 samples
    for i in range(100):
        m_val = mc_means[i]
        # View 1: 95%
        multiview_records.append({
            "view": "95_n100",
            "sample_id": i + 1,
            "sample_mean": np.round(m_val, 3),
            "ci_lower": np.round(mc_ci_lower_95[i], 3),
            "ci_upper": np.round(mc_ci_upper_95[i], 3),
            "covered": bool(mc_ci_lower_95[i] <= mu_true <= mc_ci_upper_95[i])
        })
        # View 2: 90%
        multiview_records.append({
            "view": "90_n100",
            "sample_id": i + 1,
            "sample_mean": np.round(m_val, 3),
            "ci_lower": np.round(mc_ci_lower_90[i], 3),
            "ci_upper": np.round(mc_ci_upper_90[i], 3),
            "covered": bool(mc_ci_lower_90[i] <= mu_true <= mc_ci_upper_90[i])
        })
        # View 3: 99%
        multiview_records.append({
            "view": "99_n100",
            "sample_id": i + 1,
            "sample_mean": np.round(m_val, 3),
            "ci_lower": np.round(mc_ci_lower_99[i], 3),
            "ci_upper": np.round(mc_ci_upper_99[i], 3),
            "covered": bool(mc_ci_lower_99[i] <= mu_true <= mc_ci_upper_99[i])
        })

    # 5b. Generate n=30 and n=300 for 100 samples
    rng_n = np.random.default_rng(888)
    for i in range(100):
        # n = 30
        s30 = rng_n.lognormal(mean=mu_log, sigma=sigma_log, size=30)
        m30 = float(s30.mean())
        l30, u30 = compute_bootstrap_ci(s30, B=800, alpha=0.05, rng=rng_n)
        multiview_records.append({
            "view": "95_n30",
            "sample_id": i + 1,
            "sample_mean": np.round(m30, 3),
            "ci_lower": np.round(l30, 3),
            "ci_upper": np.round(u30, 3),
            "covered": bool(l30 <= mu_true <= u30)
        })

        # n = 300
        s300 = rng_n.lognormal(mean=mu_log, sigma=sigma_log, size=300)
        m300 = float(s300.mean())
        l300, u300 = compute_bootstrap_ci(s300, B=800, alpha=0.05, rng=rng_n)
        multiview_records.append({
            "view": "95_n300",
            "sample_id": i + 1,
            "sample_mean": np.round(m300, 3),
            "ci_lower": np.round(l300, 3),
            "ci_upper": np.round(u300, 3),
            "covered": bool(l300 <= mu_true <= u300)
        })

    df_multiview = pd.DataFrame(multiview_records)
    multiview_csv = os.path.join(proc_dir, "interactive_caterpillar_multiview.csv")
    df_multiview.to_csv(multiview_csv, index=False)
    print(f"[4/5] Multi-view interactive variations generated and saved to: {multiview_csv}")

    # Also keep caterpillar_sample100.csv updated with baseline view
    df_caterpillar = df_multiview[df_multiview["view"] == "95_n100"].copy()
    df_caterpillar.to_csv(os.path.join(proc_dir, "caterpillar_sample100.csv"), index=False)

    # 6. Null Hypothesis Simulation (H0: mu = 48.0k)
    mu_null = 48.0
    B_null = 10000
    mu_log_null = np.log(mu_null) - 0.5 * (sigma_log ** 2)

    null_samples = rng.lognormal(mean=mu_log_null, sigma=sigma_log, size=(B_null, n_sample))
    null_means = null_samples.mean(axis=1)

    # Absolute-distance two-sided test consistent with empirical p-value
    abs_diffs_null = np.abs(null_means - mu_null)
    c_95 = float(np.quantile(abs_diffs_null, 0.95))
    crit_lower = float(mu_null - c_95)
    crit_upper = float(mu_null + c_95)

    diff_from_null = float(np.abs(sample_mean - mu_null))
    extreme_mask = abs_diffs_null >= diff_from_null
    p_value = float((np.sum(extreme_mask) + 1) / (B_null + 1))

    # Empirical power across the M=1,000 Monte Carlo samples under the true DGP (mu = 50.0k)
    empirical_power = float(np.mean(np.abs(mc_means - mu_null) >= c_95))

    df_null = pd.DataFrame({
        "simulation_id": np.arange(1, B_null + 1),
        "null_sample_mean": np.round(null_means, 4)
    })
    df_null.to_csv(os.path.join(proc_dir, "null_distribution_10000.csv"), index=False)

    summary_data = {
        "mu_true": mu_true,
        "sigma_true": sigma_true,
        "n_sample": n_sample,
        "sample_mean": sample_mean,
        "sample_sd": sample_sd,
        "sample_se": sample_se,
        "boot_ci_lower": float(ci_lower),
        "boot_ci_upper": float(ci_upper),
        "M_sim": M_sim,
        "empirical_coverage": empirical_coverage_95,
        "empirical_coverage_90": empirical_coverage_90,
        "empirical_coverage_99": empirical_coverage_99,
        "mu_null": mu_null,
        "crit_lower": float(crit_lower),
        "crit_upper": float(crit_upper),
        "c_95_dist": float(c_95),
        "empirical_p_value": float(p_value),
        "empirical_power": float(empirical_power)
    }
    pd.DataFrame([summary_data]).to_csv(os.path.join(proc_dir, "simulation_parameters_summary.csv"), index=False)
    print(f"[5/5] Master summary updated: Rejection bounds=[${crit_lower:.2f}k, ${crit_upper:.2f}k], p-value={p_value:.4f}, Power={empirical_power*100:.1f}%")

if __name__ == "__main__":
    main()
