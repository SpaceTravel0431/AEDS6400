#!/usr/bin/env python3
"""
03_ige_analysis.py
Estimates Intergenerational Elasticity (IGE) regressions:
  1. Model 1: Single-Year Child (2016) on Single-Year Father (1979)
  2. Model 2: Multi-Year Avg Father (1979-1983) on Single-Year Child (2016)
  3. Model 3: Multi-Year Avg Father (1979-1983) on Multi-Year Avg Child (2014-2018)
  4. Life-Cycle Bias Models: Stratifying children by age (<35 vs >=35 and 4 age cohorts)
Uses cluster-robust standard errors grouped by father ID.
Exports publication-quality figures and summary regression tables.
"""

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "psid_intergen.db"
FIG_DIR = BASE_DIR / "results" / "figures"
TAB_DIR = BASE_DIR / "results" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Set consistent plotting aesthetic
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300
})

def main():
    conn = sqlite3.connect(DB_PATH)

    sql = """
    WITH father_avg AS (
        SELECT 
            person_id AS father_id,
            COUNT(income_year) AS father_years_obs,
            AVG(family_income) AS father_income_avg,
            MAX(CASE WHEN income_year = 1979 THEN family_income END) AS father_income_1979
        FROM annual_income
        WHERE income_year BETWEEN 1979 AND 1983
        GROUP BY person_id
        HAVING COUNT(income_year) >= 3
    ),
    child_avg AS (
        SELECT 
            person_id AS child_id,
            COUNT(income_year) AS child_years_obs,
            AVG(family_income) AS child_income_avg,
            MAX(CASE WHEN income_year = 2016 THEN family_income END) AS child_income_2016,
            MAX(CASE WHEN income_year = 2016 THEN age END) AS child_age_2017
        FROM annual_income
        WHERE income_year IN (2014, 2016, 2018)
        GROUP BY person_id
        HAVING COUNT(income_year) >= 1
    )
    SELECT 
        c.person_id AS child_id,
        c.sex AS child_sex,
        ca.child_age_2017,
        ca.child_income_2016,
        ca.child_income_avg,
        ca.child_years_obs,
        f.person_id AS father_id,
        fa.father_income_1979,
        fa.father_income_avg,
        fa.father_years_obs
    FROM individuals AS c
    INNER JOIN father_avg AS fa
        ON c.father_id = fa.father_id
    INNER JOIN child_avg AS ca
        ON c.person_id = ca.child_id
    INNER JOIN individuals AS f
        ON c.father_id = f.person_id
    WHERE ca.child_income_2016 > 0 
      AND fa.father_income_1979 > 0
      AND ca.child_age_2017 BETWEEN 25 AND 55;
    """
    df = pd.read_sql_query(sql, conn)
    conn.close()

    print(f"Sample size for econometric estimation: {len(df):,}")
    print(f"Distinct fathers (clusters): {df['father_id'].nunique():,}")

    # Log transformations
    df["ln_c_inc16"] = np.log(df["child_income_2016"])
    df["ln_c_inc_avg"] = np.log(df["child_income_avg"])
    df["ln_f_inc79"] = np.log(df["father_income_1979"])
    df["ln_f_inc_avg"] = np.log(df["father_income_avg"])

    # 1. Regressions with Cluster-Robust Standard Errors (grouped by father_id)
    # Model 1: Single Year (Child 2016 on Father 1979)
    m1 = sm.OLS(df["ln_c_inc16"], sm.add_constant(df["ln_f_inc79"])).fit(
        cov_type="cluster", cov_kwds={"groups": df["father_id"]}
    )

    # Model 2: Multi-Year Father (Child 2016 on Father 1979-1983 avg)
    m2 = sm.OLS(df["ln_c_inc16"], sm.add_constant(df["ln_f_inc_avg"])).fit(
        cov_type="cluster", cov_kwds={"groups": df["father_id"]}
    )

    # Model 3: Both Multi-Year Permanent Income (Child 2014-2018 avg on Father 1979-1983 avg)
    m3 = sm.OLS(df["ln_c_inc_avg"], sm.add_constant(df["ln_f_inc_avg"])).fit(
        cov_type="cluster", cov_kwds={"groups": df["father_id"]}
    )

    # Model 4: Life Cycle - Young (<35)
    df_young = df[df["child_age_2017"] < 35]
    m4 = sm.OLS(df_young["ln_c_inc16"], sm.add_constant(df_young["ln_f_inc_avg"])).fit(
        cov_type="cluster", cov_kwds={"groups": df_young["father_id"]}
    )

    # Model 5: Life Cycle - Prime Age (>=35)
    df_prime = df[df["child_age_2017"] >= 35]
    m5 = sm.OLS(df_prime["ln_c_inc16"], sm.add_constant(df_prime["ln_f_inc_avg"])).fit(
        cov_type="cluster", cov_kwds={"groups": df_prime["father_id"]}
    )

    # Summary Table Construction
    models = [m1, m2, m3, m4, m5]
    col_names = [
        "1. Single-Year (1979 / 2016)",
        "2. Multi-Year Father (1979–83)",
        "3. Both Multi-Year Averaged",
        "4. Young Offspring (Age < 35)",
        "5. Prime-Age Offspring (Age 35–55)"
    ]

    table_data = []
    for m, name in zip(models, col_names):
        indep_var = [c for c in m.params.index if c != "const"][0]
        beta = m.params[indep_var]
        se = m.bse[indep_var]
        pval = m.pvalues[indep_var]
        table_data.append({
            "Specification": name,
            "IGE (Beta)": f"{beta:.3f}",
            "Clustered SE": f"({se:.3f})",
            "p-value": f"{pval:.4f}",
            "R-squared": f"{m.rsquared:.3f}",
            "Sample Size": f"{int(m.nobs):,}"
        })

    summary_df = pd.DataFrame(table_data)
    table_csv = TAB_DIR / "ige_regression_results.csv"
    summary_df.to_csv(table_csv, index=False)

    # Formal Interaction Test: Difference between Young (<35) and Prime-Age (>=35)
    df["older"] = (df["child_age_2017"] >= 35).astype(int)
    df["interaction"] = df["ln_f_inc_avg"] * df["older"]
    X_inter = sm.add_constant(df[["ln_f_inc_avg", "older", "interaction"]])
    interaction_model = sm.OLS(df["ln_c_inc16"], X_inter).fit(
        cov_type="cluster", cov_kwds={"groups": df["father_id"]}
    )
    print(f"\n--- Age Interaction Model Test ---")
    print(f"Age-group slope difference (Delta Beta): {interaction_model.params['interaction']:.3f}")
    print(f"Clustered SE: {interaction_model.bse['interaction']:.3f}")
    print(f"p-value: {interaction_model.pvalues['interaction']:.4f}")

    # --- ROBUSTNESS AND SENSITIVITY ANALYSIS ---
    raw = pd.read_sql_query('SELECT ER30001 * 1000 + ER30002 AS pid, ER30315, ER34503, ER34502, ER32018 FROM psid_raw', sqlite3.connect(DB_PATH))
    raw_dict_1980 = raw.set_index('pid')['ER30315'].to_dict()
    raw_dict_2017 = raw.set_index('pid')['ER34503'].to_dict()
    raw_dict_2017_seq = raw.set_index('pid')['ER34502'].to_dict()
    raw_dict_fbirth = raw.set_index('pid')['ER32018'].to_dict()

    df['father_rel1980'] = df['father_id'].map(raw_dict_1980)
    df['child_rel2017'] = df['child_id'].map(raw_dict_2017)
    df['child_seq2017'] = df['child_id'].map(raw_dict_2017_seq)
    df['father_birth_year'] = df['child_id'].map(raw_dict_fbirth)

    # 1. Baseline
    b_s = m1
    b_m = m2

    # 2. Exclude <= 100
    df_no100 = df[(df['father_income_1979'] > 100) & (df['child_income_2016'] > 100)]
    r1_s = sm.OLS(df_no100['ln_c_inc16'], sm.add_constant(df_no100['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_no100['father_id']})
    r1_m = sm.OLS(df_no100['ln_c_inc16'], sm.add_constant(df_no100['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_no100['father_id']})

    # 3. Father is head in 1980 (ER30315 == 1)
    df_fhead = df[df['father_rel1980'] == 1]
    r2_s = sm.OLS(df_fhead['ln_c_inc16'], sm.add_constant(df_fhead['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_fhead['father_id']})
    r2_m = sm.OLS(df_fhead['ln_c_inc16'], sm.add_constant(df_fhead['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_fhead['father_id']})

    # 4. Offspring is head or spouse in 2017 with current household sequence (ER34503 in [10, 20, 22] and ER34502 < 50)
    df_chead = df[df['child_rel2017'].isin([10, 20, 22]) & (df['child_seq2017'] < 50)]
    r3_s = sm.OLS(df_chead['ln_c_inc16'], sm.add_constant(df_chead['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_chead['father_id']})
    r3_m = sm.OLS(df_chead['ln_c_inc16'], sm.add_constant(df_chead['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_chead['father_id']})

    # 5. Both
    df_both = df[(df['father_rel1980'] == 1) & (df['child_rel2017'].isin([10, 20, 22])) & (df['child_seq2017'] < 50)]
    r4_s = sm.OLS(df_both['ln_c_inc16'], sm.add_constant(df_both['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_both['father_id']})
    r4_m = sm.OLS(df_both['ln_c_inc16'], sm.add_constant(df_both['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_both['father_id']})

    # 6. Fathers aged 25-54 in 1979 (born between 1925 and 1954)
    df_fprime = df[(df['father_birth_year'] >= 1925) & (df['father_birth_year'] <= 1954)]
    r6_s = sm.OLS(df_fprime['ln_c_inc16'], sm.add_constant(df_fprime['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_fprime['father_id']})
    r6_m = sm.OLS(df_fprime['ln_c_inc16'], sm.add_constant(df_fprime['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_fprime['father_id']})

    # 7. Balanced Panel (Strict 5-year father observation and 3-wave child observation)
    df_bal = df[(df['father_years_obs'] == 5) & (df['child_years_obs'] == 3)]
    r5_s = sm.OLS(df_bal['ln_c_inc16'], sm.add_constant(df_bal['ln_f_inc79'])).fit(cov_type='cluster', cov_kwds={'groups': df_bal['father_id']})
    r5_m = sm.OLS(df_bal['ln_c_inc16'], sm.add_constant(df_bal['ln_f_inc_avg'])).fit(cov_type='cluster', cov_kwds={'groups': df_bal['father_id']})

    rob_data = [
        {'Sample Specification': 'Baseline Sample', 'Sample Size (N)': f'{len(df):,}', 'Single-Year IGE': f'{b_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({b_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{b_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({b_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Exclude Incomes <= $100', 'Sample Size (N)': f'{len(df_no100):,}', 'Single-Year IGE': f'{r1_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r1_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r1_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r1_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Fathers as Household Heads (1980)', 'Sample Size (N)': f'{len(df_fhead):,}', 'Single-Year IGE': f'{r2_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r2_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r2_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r2_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Offspring as Heads/Spouses (2017)', 'Sample Size (N)': f'{len(df_chead):,}', 'Single-Year IGE': f'{r3_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r3_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r3_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r3_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Both Household-Role Restrictions', 'Sample Size (N)': f'{len(df_both):,}', 'Single-Year IGE': f'{r4_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r4_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r4_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r4_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Fathers Aged 25–54 (1979)', 'Sample Size (N)': f'{len(df_fprime):,}', 'Single-Year IGE': f'{r6_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r6_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r6_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r6_m.bse["ln_f_inc_avg"]:.3f})'},
        {'Sample Specification': 'Balanced Panel (5-Yr F, 3-W C)', 'Sample Size (N)': f'{len(df_bal):,}', 'Single-Year IGE': f'{r5_s.params["ln_f_inc79"]:.3f}', 'Single SE': f'({r5_s.bse["ln_f_inc79"]:.3f})', 'Father-Average IGE': f'{r5_m.params["ln_f_inc_avg"]:.3f}', 'Avg SE': f'({r5_m.bse["ln_f_inc_avg"]:.3f})'}
    ]

    rob_df = pd.DataFrame(rob_data)
    rob_csv = TAB_DIR / 'robustness_results.csv'
    rob_df.to_csv(rob_csv, index=False)
    print("\n--- Robustness & Sensitivity Results Table ---")
    print(rob_df.to_string(index=False))

    # --- CPI DEFLATION SENSITIVITY CALCULATION ---
    # Source: U.S. BLS Consumer Price Index for All Urban Consumers (CPI-U), 1982-84=100
    cpi_map = {
        1979: 72.6, 1980: 82.4, 1981: 90.9, 1982: 96.5, 1983: 99.6,
        2014: 236.7, 2016: 240.0, 2018: 251.1
    }
    ai_raw = pd.read_sql_query("SELECT person_id, income_year, family_income, age FROM annual_income", sqlite3.connect(DB_PATH))
    ai_raw["cpi"] = ai_raw["income_year"].map(cpi_map)
    ai_raw["real_income"] = ai_raw["family_income"] / (ai_raw["cpi"] / 100.0)

    f_real_grp = ai_raw[ai_raw["income_year"].between(1979, 1983)].groupby("person_id").filter(lambda g: len(g) >= 3)
    f_real_df = f_real_grp.groupby("person_id").agg(
        f_real_avg=("real_income", "mean"),
        f_real_79=("real_income", lambda s: s[f_real_grp.loc[s.index, "income_year"] == 1979].iloc[0] if (f_real_grp.loc[s.index, "income_year"] == 1979).any() else np.nan)
    ).reset_index()

    c_real_grp = ai_raw[ai_raw["income_year"].isin([2014, 2016, 2018])].groupby("person_id").filter(lambda g: len(g) >= 1)
    c_real_df = c_real_grp.groupby("person_id").agg(
        c_real_avg=("real_income", "mean"),
        c_real_16=("real_income", lambda s: s[c_real_grp.loc[s.index, "income_year"] == 2016].iloc[0] if (c_real_grp.loc[s.index, "income_year"] == 2016).any() else np.nan),
        c_age_17=("age", lambda s: s[c_real_grp.loc[s.index, "income_year"] == 2016].iloc[0] if (c_real_grp.loc[s.index, "income_year"] == 2016).any() else np.nan)
    ).reset_index()

    ind_df = pd.read_sql_query("SELECT person_id AS child_id, father_id FROM individuals", sqlite3.connect(DB_PATH))
    m_real = ind_df.merge(f_real_df, left_on="father_id", right_on="person_id", suffixes=("", "_f"))
    m_real = m_real.merge(c_real_df, left_on="child_id", right_on="person_id", suffixes=("", "_c"))
    m_real = m_real[(m_real["c_real_16"] > 0) & (m_real["f_real_79"] > 0) & (m_real["c_age_17"].between(25, 55))]

    m_real["ln_c_r16"] = np.log(m_real["c_real_16"])
    m_real["ln_c_ravg"] = np.log(m_real["c_real_avg"])
    m_real["ln_f_r79"] = np.log(m_real["f_real_79"])
    m_real["ln_f_ravg"] = np.log(m_real["f_real_avg"])

    r_cpi_s = sm.OLS(m_real["ln_c_r16"], sm.add_constant(m_real["ln_f_r79"])).fit(cov_type="cluster", cov_kwds={"groups": m_real["father_id"]})
    r_cpi_m = sm.OLS(m_real["ln_c_r16"], sm.add_constant(m_real["ln_f_ravg"])).fit(cov_type="cluster", cov_kwds={"groups": m_real["father_id"]})
    r_cpi_b = sm.OLS(m_real["ln_c_ravg"], sm.add_constant(m_real["ln_f_ravg"])).fit(cov_type="cluster", cov_kwds={"groups": m_real["father_id"]})

    cpi_table = pd.DataFrame([
        {"Specification": "Single-Year (1979 / 2016)", "Nominal β": f"{m1.params['ln_f_inc79']:.6f}", "CPI-Adjusted β": f"{r_cpi_s.params['ln_f_r79']:.6f}", "Difference": f"{r_cpi_s.params['ln_f_r79'] - m1.params['ln_f_inc79']:+.6f}"},
        {"Specification": "Multi-Year Father (1979–83)", "Nominal β": f"{m2.params['ln_f_inc_avg']:.6f}", "CPI-Adjusted β": f"{r_cpi_m.params['ln_f_ravg']:.6f}", "Difference": f"{r_cpi_m.params['ln_f_ravg'] - m2.params['ln_f_inc_avg']:+.6f}"},
        {"Specification": "Both Multi-Year Averaged", "Nominal β": f"{m3.params['ln_f_inc_avg']:.6f}", "CPI-Adjusted β": f"{r_cpi_b.params['ln_f_ravg']:.6f}", "Difference": f"{r_cpi_b.params['ln_f_ravg'] - m3.params['ln_f_inc_avg']:+.6f}"}
    ])
    cpi_csv = TAB_DIR / "cpi_deflation_sensitivity.csv"
    cpi_table.to_csv(cpi_csv, index=False)
    print("\n--- CPI Deflation Sensitivity Comparison Table ---")
    print(cpi_table.to_string(index=False))

    print("\n--- Regression Results Table ---")
    print(summary_df.to_string(index=False))

    # --- FIGURE 1: Scatter and Regression Lines (Single-Year vs Multi-Year) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Panel A: Single-Year
    sns.regplot(
        data=df, x="ln_f_inc79", y="ln_c_inc16", ax=axes[0],
        scatter_kws={"alpha": 0.18, "color": "#1f77b4", "s": 18},
        line_kws={"color": "#d62728", "linewidth": 2.2, "label": f"OLS Fit (β = {m1.params['ln_f_inc79']:.3f})"}
    )
    axes[0].set_title("(A) Single-Year Family Income (1979 vs 2016)", fontweight="bold")
    axes[0].set_xlabel("Log Father Family Income (1979)", fontweight="bold")
    axes[0].set_ylabel("Log Offspring Family Income (2016)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True)
    axes[0].text(
        0.05, 0.10,
        f"β = {m1.params['ln_f_inc79']:.3f} (Clustered SE: {m1.bse['ln_f_inc79']:.3f})\n$R^2$ = {m1.rsquared:.3f}\nN = {int(m1.nobs):,}",
        transform=axes[0].transAxes,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc")
    )

    # Panel B: Multi-Year Average
    sns.regplot(
        data=df, x="ln_f_inc_avg", y="ln_c_inc_avg", ax=axes[1],
        scatter_kws={"alpha": 0.18, "color": "#2ca02c", "s": 18},
        line_kws={"color": "#9467bd", "linewidth": 2.2, "label": f"OLS Fit (β = {m3.params['ln_f_inc_avg']:.3f})"}
    )
    axes[1].set_title("(B) Multi-Year Averaged Family Income", fontweight="bold")
    axes[1].set_xlabel("Log Father Multi-Year Family Income (1979–1983)", fontweight="bold")
    axes[1].set_ylabel("Log Offspring Multi-Year Family Income (2014–2018)", fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True)
    axes[1].text(
        0.05, 0.10,
        f"β = {m3.params['ln_f_inc_avg']:.3f} (Clustered SE: {m3.bse['ln_f_inc_avg']:.3f})\n$R^2$ = {m3.rsquared:.3f}\nN = {int(m3.nobs):,}",
        transform=axes[1].transAxes,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc")
    )

    plt.tight_layout()
    fig1_path = FIG_DIR / "fig1_single_vs_multiyear_ige.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Saved Figure 1 to: {fig1_path}")

    # --- FIGURE 2: Life-Cycle Bias by Child Age Cohort ---
    # Correct boundary to 56 so age 55 is fully included: [25, 30, 35, 42, 56)
    age_bins = [25, 30, 35, 42, 56]
    age_labels = ["25–29", "30–34", "35–41", "42–55"]
    df["age_group"] = pd.cut(df["child_age_2017"], bins=age_bins, labels=age_labels, right=False)

    cohort_estimates = []
    for grp in age_labels:
        sub_grp = df[df["age_group"] == grp]
        reg_grp = sm.OLS(sub_grp["ln_c_inc16"], sm.add_constant(sub_grp["ln_f_inc_avg"])).fit(
            cov_type="cluster", cov_kwds={"groups": sub_grp["father_id"]}
        )
        b = reg_grp.params["ln_f_inc_avg"]
        se = reg_grp.bse["ln_f_inc_avg"]
        cohort_estimates.append({
            "age_group": grp,
            "beta": b,
            "ci_lower": b - 1.96 * se,
            "ci_upper": b + 1.96 * se,
            "clustered_se": se,
            "n": len(sub_grp)
        })

    cohort_df = pd.DataFrame(cohort_estimates)
    cohort_df.to_csv(TAB_DIR / "lifecycle_bias_by_age.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x_pos = np.arange(len(cohort_df))
    ax.errorbar(
        x_pos, cohort_df["beta"],
        yerr=[cohort_df["beta"] - cohort_df["ci_lower"], cohort_df["ci_upper"] - cohort_df["beta"]],
        fmt="o", color="#1f77b4", ecolor="#1f77b4", elinewidth=2.5, capsize=6, capthick=2, markersize=8
    )
    ax.plot(x_pos, cohort_df["beta"], color="#1f77b4", linestyle="--", alpha=0.7)

    # Benchmark: Full-sample estimate using same dependent variable (Child 2016 on Father Avg)
    ax.axhline(
        m2.params["ln_f_inc_avg"], color="#d62728", linestyle=":",
        label=f"Full-Sample Benchmark: Child 2016 on Father Avg (β = {m2.params['ln_f_inc_avg']:.3f})"
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(cohort_df["age_group"], fontweight="bold")
    ax.set_xlabel("Offspring Age Cohort in 2017", fontweight="bold")
    ax.set_ylabel("Estimated IGE (β with 95% Clustered CI)", fontweight="bold")
    ax.set_title("Age-Cohort Differences in Estimated Intergenerational Elasticity", fontweight="bold")
    ax.legend(loc="upper left")

    # Annotate points above the CI to avoid overlap
    for i, row in cohort_df.iterrows():
        y_text = row["ci_upper"] + 0.02
        ax.annotate(
            f"β = {row['beta']:.3f}\n(N={row['n']:,})",
            (x_pos[i], y_text),
            ha="center", fontsize=9.5
        )

    ax.set_ylim(0.20, 0.76)
    plt.tight_layout()
    fig2_path = FIG_DIR / "fig2_lifecycle_bias.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"Saved Figure 2 to: {fig2_path}")

    # --- FIGURE 3: Attenuation Bias Shrinkage Illustration ---
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    spec_labels = [
        "1. Single-Year Father\n(Snapshot 1979)",
        "2. Multi-Year Father\n(5-Yr Avg 1979–83)",
        "3. Both Multi-Year\n(Father 5-Yr, Child 3-Wave)"
    ]
    betas = [m1.params["ln_f_inc79"], m2.params["ln_f_inc_avg"], m3.params["ln_f_inc_avg"]]
    ses = [m1.bse["ln_f_inc79"], m2.bse["ln_f_inc_avg"], m3.bse["ln_f_inc_avg"]]
    colors = ["#d95f02", "#7570b3", "#1b9e77"]

    bars = ax.bar(spec_labels, betas, yerr=[1.96 * s for s in ses], capsize=6, color=colors, alpha=0.85, width=0.52)
    ax.set_ylabel("Estimated Intergenerational Elasticity (β)", fontweight="bold")
    ax.set_title("Mitigating Attenuation Bias: Multi-Year Averaging Reduces Transitory Noise", fontweight="bold")
    ax.set_ylim(0, 0.65)

    for bar, b in zip(bars, betas):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, yval / 2.0,
            f"β = {b:.3f}", ha="center", va="center", color="white", fontweight="bold", fontsize=11
        )

    plt.tight_layout()
    fig3_path = FIG_DIR / "fig3_attenuation_bias_comparison.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"Saved Figure 3 to: {fig3_path}")

if __name__ == "__main__":
    main()
