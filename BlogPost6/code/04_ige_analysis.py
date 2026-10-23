#!/usr/bin/env python3
"""Step 3 — IGE, single-year vs multi-year, and the life-cycle gradient.

Outputs
-------
results/tables/ige_regression_results.csv
results/tables/lifecycle_bias_by_age.csv
results/figures/fig1_schema.png
results/figures/fig2_single_vs_multiyear_ige.png
results/figures/fig3_lifecycle_bias.png
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplcache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import sqlite3
import statsmodels.formula.api as smf

DB = ROOT / "data" / "psid_intergen.db"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25,
})
NAVY, RED, GREEN, GREY = "#011F5B", "#990000", "#2E7D32", "#7a8aa8"

df = pd.read_csv(TABLES / "analysis_sample.csv")
con = sqlite3.connect(DB)


def fit_cluster(formula: str, data: pd.DataFrame):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["parent_id"]}
    )


# ------------------------------------------------------------------ schema
def draw_schema() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    boxes = {
        "individuals\nperson_id (PK)\nfid1968, pn\nsex, birth_year": (0.03, 0.56),
        "parent_child (view)\nchild_id\nparent_id\nrelation": (0.55, 0.56),
        "annual_income\nperson_id (FK)\nsurvey_year (FK)\nfamily_income\nis_own_family": (0.03, 0.06),
        "waves\nsurvey_year (PK)\nincome_year\nincome_var": (0.55, 0.06),
    }
    for text, (x, y) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), 0.36, 0.33,
                                    boxstyle="round,pad=0.02,rounding_size=0.02",
                                    linewidth=1.2, edgecolor=NAVY, facecolor="#F4F7FB"))
        ax.text(x + 0.18, y + 0.165, text, ha="center", va="center", fontsize=8.5)
    arrow = dict(arrowstyle="-|>", color=RED, lw=1.2, mutation_scale=10)
    ax.add_patch(FancyArrowPatch((0.39, 0.72), (0.55, 0.72), **arrow))
    ax.add_patch(FancyArrowPatch((0.39, 0.22), (0.55, 0.22), **arrow))
    ax.add_patch(FancyArrowPatch((0.21, 0.56), (0.21, 0.39), **arrow))
    ax.text(0.20, 0.47, "person_id", fontsize=7.5, color=RED, ha="right")
    ax.text(0.47, 0.245, "survey_year", fontsize=7.5, color=RED, ha="center")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_schema.png")
    plt.close(fig)


# --------------------------------------------------------------- main specs
SPECS = [
    ("single parent, single child", "log_parent_income_1980", "log_child_income_2015"),
    ("multi-year parent, single child", "log_parent_mean_income", "log_child_income_2015"),
    ("multi-year parent, multi-year child", "log_parent_mean_income", "log_child_mean_income"),
    ("single parent, multi-year child", "log_parent_income_1980", "log_child_mean_income"),
]
rows = []
for label, x, y in SPECS:
    fit = fit_cluster(f"{y} ~ {x}", df)
    rows.append({
        "specification": label,
        "parent_measure": "1980 only" if "1980" in x else "1980-84 mean",
        "child_measure": "2015 only" if "2015" in y else "2015-19 mean",
        "beta": fit.params[x], "std_error": fit.bse[x],
        "t": fit.tvalues[x], "p_value": fit.pvalues[x],
        "n": int(fit.nobs), "r2": fit.rsquared,
    })

fit_ctl = fit_cluster(
    "log_child_mean_income ~ log_parent_mean_income + age_2015 + C(child_sex)", df
)
rows.append({
    "specification": "multi-year both + age & sex controls",
    "parent_measure": "1980-84 mean", "child_measure": "2015-19 mean",
    "beta": fit_ctl.params["log_parent_mean_income"],
    "std_error": fit_ctl.bse["log_parent_mean_income"],
    "t": fit_ctl.tvalues["log_parent_mean_income"],
    "p_value": fit_ctl.pvalues["log_parent_mean_income"],
    "n": int(fit_ctl.nobs), "r2": fit_ctl.rsquared,
})
main = pd.DataFrame(rows)
main.to_csv(TABLES / "ige_regression_results.csv", index=False)

# ------------------------------------------------------- age gradient
# Person-year panel: every adult wave with own-family income, pooled.
child_ids_sql = ",".join(map(str, df.child_id.astype(int)))
panel = pd.read_sql_query(f"""
    SELECT a.person_id AS child_id, a.age, a.family_income
    FROM annual_income AS a
    WHERE a.survey_year BETWEEN 2015 AND 2019
      AND a.family_income > 0
      AND a.is_own_family = 1
      AND a.person_id IN ({child_ids_sql})
""", con)
panel = panel.merge(df[["child_id", "parent_id", "log_parent_mean_income"]], on="child_id")
panel = panel[panel["age"].between(25, 55)].copy()
panel["log_child"] = np.log(panel["family_income"])
panel["age_bin"] = pd.cut(panel["age"], bins=[25, 30, 35, 42, 56], right=False,
                          labels=["25-29", "30-34", "35-41", "42-55"])

age_rows = []
for label, grp in panel.groupby("age_bin", observed=True):
    fit = smf.ols("log_child ~ log_parent_mean_income", data=grp).fit(
        cov_type="cluster", cov_kwds={"groups": grp["parent_id"]})
    age_rows.append({
        "age_bin": str(label), "n_person_years": len(grp),
        "n_persons": grp.child_id.nunique(),
        "beta": fit.params["log_parent_mean_income"],
        "std_error": fit.bse["log_parent_mean_income"],
        "ci_low": fit.conf_int().loc["log_parent_mean_income", 0],
        "ci_high": fit.conf_int().loc["log_parent_mean_income", 1],
    })
by_age = pd.DataFrame(age_rows)
by_age.to_csv(TABLES / "lifecycle_bias_by_age.csv", index=False)

pooled_panel = smf.ols("log_child ~ log_parent_mean_income", data=panel).fit(
    cov_type="cluster", cov_kwds={"groups": panel["parent_id"]})
pooled_beta = pooled_panel.params["log_parent_mean_income"]

# pre-specified contrast: youngest bin vs the early-40s peak
young = panel[panel.age.between(25, 29) | panel.age.between(35, 41)].copy()
young["peak"] = (young["age"] >= 35).astype(int)
contrast = smf.ols("log_child ~ log_parent_mean_income*peak", data=young).fit(
    cov_type="cluster", cov_kwds={"groups": young["parent_id"]})
delta = contrast.params["log_parent_mean_income:peak"]
delta_se = contrast.bse["log_parent_mean_income:peak"]
delta_p = contrast.pvalues["log_parent_mean_income:peak"]

# ---------------------------------------------------------------- figures
draw_schema()

# Figure 2: two panels, single vs multi
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
for ax, (x, y, title, color) in zip(axes, [
    ("log_parent_income_1980", "log_child_income_2015",
     "(A) Single year", NAVY),
    ("log_parent_mean_income", "log_child_mean_income",
     "(B) Multi-year means", GREEN),
]):
    d = df[[x, y]].dropna().rename(columns={x: "lx", y: "ly"})
    d["bin"] = pd.qcut(d["lx"], 20, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(x=("lx", "mean"), y=("ly", "mean"),
                                            n=("ly", "size")).reset_index()
    ax.scatter(g.x, g.y, s=np.sqrt(g.n) * 2.0, color=color, alpha=0.85, zorder=3)
    fit = smf.ols("ly ~ lx", data=d).fit()
    xlo, xhi = d.lx.quantile(0.01), d.lx.quantile(0.99)
    xx = np.linspace(xlo, xhi, 100)
    ax.plot(xx, fit.params["Intercept"] + fit.params["lx"] * xx, color=RED, lw=1.6)
    ax.set_xlim(xlo, xhi)
    ax.set_title(f"{title}: $\\beta$ = {fit.params['lx']:.2f}")
    ax.set_xlabel("log parental income")
axes[0].set_ylabel("log child income")
fig.suptitle("One year vs several years", y=1.02)
fig.tight_layout()
fig.savefig(FIGS / "fig2_single_vs_multiyear_ige.png", bbox_inches="tight")
plt.close(fig)

# Figure 3: age gradient
fig, ax = plt.subplots(figsize=(6.4, 4.1))
ax.errorbar(range(len(by_age)), by_age.beta,
            yerr=[by_age.beta - by_age.ci_low, by_age.ci_high - by_age.beta],
            fmt="o", color=NAVY, ecolor=GREY, capsize=4, ms=7)
ax.axhline(pooled_beta, color=RED, ls="--", lw=1.4)
ax.set_xticks(range(len(by_age)),
              [f"{b}\n(n={n:,})" for b, n in zip(by_age.age_bin, by_age.n_person_years)])
ax.set_xlabel("child age when income is measured")
ax.set_ylabel("IGE (95% CI, clustered by father)")
ax.set_title(f"25-29 vs 35-41: +{delta:.2f} (p = {delta_p:.3f})")
fig.tight_layout()
fig.savefig(FIGS / "fig3_lifecycle_bias.png")
plt.close(fig)

# ---------------------------------------------------------------- summary
lines = [
    f"IGE results (father-child pairs, N = {len(df):,}, {df.parent_id.nunique():,} fathers)",
    "=" * 66,
    main.to_string(index=False, float_format=lambda x: f"{x:,.3f}"),
    "",
    "IGE by child age (2015-19 person-years)",
    "-" * 66,
    by_age.to_string(index=False, float_format=lambda x: f"{x:,.3f}"),
    f"25-29 vs 35-41 contrast: {delta:.3f} (s.e. {delta_se:.3f}, p = {delta_p:.3f})",
]
print("\n".join(lines))
