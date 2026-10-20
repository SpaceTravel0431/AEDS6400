#!/usr/bin/env python3
"""
==============================================================================
Script: 02_analyze_and_map.py
Author: Jingyang Zuo
Course: AEDS 6400: Computational Methods for Economists
Topic:  GIS Spatial Analysis & Cartography (GeoPandas & Matplotlib)
Source: U.S. Census Bureau Cartographic Boundaries (2020) & ACS (2015-2019)
==============================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

print("=" * 78)
print("Starting Python GIS Spatial Analysis & Figure Production...")
print("=" * 78)

# 1. Directory Setup
PROJECT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT / "data" / "raw"
DERIVED_DIR = PROJECT / "data" / "derived"
FIGURES_DIR = PROJECT / "results" / "figures"
TABLES_DIR = PROJECT / "results" / "tables"

for d in [FIGURES_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 2. Load Processed Spatial Data from GeoPackage
gpkg_path = DERIVED_DIR / "us_county_income.gpkg"
gdf = gpd.read_file(gpkg_path, layer="county_income")
print(f"Loaded GeoPackage with {len(gdf)} county polygons. CRS: {gdf.crs}")

# Clean and prepare attributes
gdf["median_household_income"] = pd.to_numeric(gdf["median_household_income"], errors="coerce")
gdf["pct_bachelors"] = pd.to_numeric(gdf["pct_bachelors"], errors="coerce")
gdf["population_2020"] = pd.to_numeric(gdf["population_2020"], errors="coerce")

# Re-compute income quintiles on valid observed values
gdf["income_quintile"] = pd.qcut(
    gdf["median_household_income"].dropna(),
    q=5,
    labels=["Q1: Bottom 20%", "Q2: 20-40%", "Q3: 40-60%", "Q4: 60-80%", "Q5: Top 20%"]
)

# ------------------------------------------------------------------------------
# FIGURE 1: National GIS Choropleth Map in Conus Albers Projection (EPSG:5070)
# ------------------------------------------------------------------------------
print("Generating Figure 1: National County Income Choropleth...")

fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)

gdf.plot(
    column="median_household_income",
    cmap="plasma",
    legend=True,
    edgecolor="white",
    linewidth=0.15,
    missing_kwds={"color": "#d9d9d9", "label": "Missing data"},
    legend_kwds={
        "orientation": "horizontal",
        "label": "Median Household Income (USD)",
        "shrink": 0.55,
        "pad": 0.04,
        "aspect": 30,
        "format": ticker.StrMethodFormatter("${x:,.0f}")
    },
    ax=ax
)

ax.set_title(
    "Where Are High- and Low-Income Areas Concentrated in the United States?\n"
    "U.S. County Median Household Income (2015-2019 ACS 5-Year Estimates, EPSG:5070 Albers)",
    fontsize=13,
    fontweight="bold",
    pad=12,
    color="#1a1a1a"
)

fig.text(
    0.5, 0.01,
    "Source: U.S. Census Bureau 2015-2019 ACS 5-Year Estimates & 2020 Cartographic County Boundaries (NAD83 / Conus Albers).",
    ha="center", fontsize=8, color="#555555"
)

ax.set_axis_off()
fig.tight_layout(rect=[0, 0.02, 1, 1])

fig1_file = FIGURES_DIR / "fig1_us_county_income_map.png"
fig.savefig(fig1_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Figure 1 saved to: {fig1_file}")

# ------------------------------------------------------------------------------
# FIGURE 2: Bivariate Spatial Comparison (Income Quintiles vs. Human Capital)
# ------------------------------------------------------------------------------
print("Generating Figure 2: Bivariate Spatial Comparison Panels...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8.2), dpi=300)

# Panel A: Income Quintiles (Horizontal legend below map)
gdf.plot(
    column="income_quintile",
    cmap="Spectral_r",
    categorical=True,
    legend=True,
    edgecolor="white",
    linewidth=0.12,
    missing_kwds={"color": "#d9d9d9", "label": "Missing"},
    legend_kwds={
        "loc": "upper center",
        "bbox_to_anchor": (0.5, -0.02),
        "ncol": 5,
        "title": "Income Quintile",
        "fontsize": 8.5,
        "title_fontsize": 9.5,
        "frameon": True,
        "facecolor": "#ffffff",
        "edgecolor": "#cccccc"
    },
    ax=ax1
)
ax1.set_title(
    "Panel A: County Median Household Income Quintiles\nFive national tiers (Q1 lowest 20% to Q5 highest 20%)",
    fontsize=11,
    fontweight="bold",
    pad=8
)
ax1.set_axis_off()

# Panel B: Higher Education Concentration
gdf.plot(
    column="pct_bachelors",
    cmap="viridis",
    legend=True,
    edgecolor="white",
    linewidth=0.12,
    missing_kwds={"color": "#d9d9d9", "label": "Missing"},
    legend_kwds={
        "orientation": "horizontal",
        "label": "Adults with Bachelor's Degree or Higher (%)",
        "shrink": 0.5,
        "pad": 0.04,
        "aspect": 30
    },
    ax=ax2
)
ax2.set_title(
    "Panel B: Human Capital Concentration\nShare of adults age 25+ with a bachelor's degree or higher",
    fontsize=11,
    fontweight="bold",
    pad=8
)
ax2.set_axis_off()

fig.suptitle(
    "Geographic Comparison of County Income Quintiles and Educational Attainment",
    fontsize=13,
    fontweight="bold",
    y=0.98
)
fig.text(
    0.5, 0.01,
    "Source: U.S. Census Bureau 2015-2019 ACS 5-Year Estimates & 2020 Cartographic County Boundaries (NAD83 / Conus Albers).",
    ha="center", fontsize=8, color="#555555"
)

fig.tight_layout(rect=[0, 0.03, 1, 0.96])
fig2_file = FIGURES_DIR / "fig2_spatial_clustering_hotspots.png"
fig.savefig(fig2_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Figure 2 saved to: {fig2_file}")

# ------------------------------------------------------------------------------
# FIGURE 3: Human Capital Sorting Mechanism by Census Region
# ------------------------------------------------------------------------------
print("Generating Figure 3: Human Capital Sorting Mechanism...")

fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

region_palette = {
    "Northeast": "#1f77b4",
    "Midwest": "#2ca02c",
    "South": "#d62728",
    "West": "#9467bd"
}

plot_df = gdf.dropna(subset=["pct_bachelors", "median_household_income", "census_region"]).copy()

for reg, sub in plot_df.groupby("census_region"):
    ax.scatter(
        sub["pct_bachelors"],
        sub["median_household_income"],
        s=np.clip(sub["population_2020"] / 8000, 10, 250),
        alpha=0.45,
        color=region_palette.get(reg, "#333333"),
        label=reg,
        edgecolors="none"
    )
    m, b = np.polyfit(sub["pct_bachelors"], sub["median_household_income"], 1)
    x_vals = np.linspace(sub["pct_bachelors"].min(), sub["pct_bachelors"].max(), 50)
    ax.plot(x_vals, m * x_vals + b, color=region_palette.get(reg, "#333333"), lw=1.8)

ax.set_title(
    "Educational Attainment and County Household Income Across U.S. Regions",
    fontsize=13,
    fontweight="bold",
    pad=10
)
ax.set_xlabel("Adult Population with Bachelor's Degree or Higher (%)", fontsize=10.5)
ax.set_ylabel("Median Household Income (USD)", fontsize=10.5)
ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("${x:,.0f}"))
ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.0f}%"))
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(title="Census Region", frameon=True, fontsize=9.5)

fig.text(
    0.5, 0.01,
    "Source: U.S. Census Bureau 2015-2019 ACS 5-Year Estimates across 3,107 continental units. Points sized by 2020 county population.",
    ha="center", fontsize=8, color="#555555"
)

fig.tight_layout(rect=[0, 0.03, 1, 1])
fig3_file = FIGURES_DIR / "fig3_income_human_capital_sorting.png"
fig.savefig(fig3_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Figure 3 saved to: {fig3_file}")

# ------------------------------------------------------------------------------
# TABLES: Regional Statistics and Top/Bottom Counties
# ------------------------------------------------------------------------------
print("Generating Summary Tables...")

# Table 1: Regional Summary (computed from the valid continental sample matching the maps)
valid_gdf = gdf.dropna(subset=["median_household_income", "census_region"]).copy()

tbl1 = valid_gdf.groupby("census_region", as_index=False).apply(
    lambda g: pd.Series({
        "Counties": int(len(g)),
        "Total_Population": int(g["population_2020"].sum()),
        "Average_Median_Income": round(g["median_household_income"].mean()),
        "Median_County_Income": round(g["median_household_income"].median()),
        "Avg_Bachelors_Pct": round(g["pct_bachelors"].mean(), 1),
        "Top_Quintile_Share": round(100 * (g["income_quintile"] == "Q5: Top 20%").mean(), 1),
        "Bottom_Quintile_Share": round(100 * (g["income_quintile"] == "Q1: Bottom 20%").mean(), 1)
    }),
    include_groups=False
).sort_values(by="Average_Median_Income", ascending=False)

tbl1_file = TABLES_DIR / "tbl1_income_summary_by_region.csv"
tbl1.to_csv(tbl1_file, index=False)
print(f"Table 1 saved to: {tbl1_file}")

# Table 2: Top 10 and Bottom 10 Counties
top10 = gdf.nlargest(10, "median_household_income")[
    ["NAMELSAD", "STUSPS", "census_region", "median_household_income", "pct_bachelors", "population_2020"]
].copy()
top10["Classification"] = "Top 10 Affluent"

bot10 = gdf.nsmallest(10, "median_household_income")[
    ["NAMELSAD", "STUSPS", "census_region", "median_household_income", "pct_bachelors", "population_2020"]
].copy()
bot10["Classification"] = "Bottom 10 Distressed"

tbl2 = pd.concat([top10, bot10])
tbl2["Rank"] = list(range(1, 11)) + list(range(1, 11))
tbl2_file = TABLES_DIR / "tbl2_top_bottom_counties.csv"
tbl2.to_csv(tbl2_file, index=False)
print(f"Table 2 saved to: {tbl2_file}")

print("=" * 78)
print("GIS Analysis & Figure Production Complete!")
print("=" * 78)
