#!/usr/bin/env python3
"""
==============================================================================
Script: 01_acquire_gis_data.py
Author: Jingyang Zuo
Course: AEDS 6400: Computational Methods for Economists
Topic:  GIS Spatial Data Acquisition & Harmonization (GeoPandas & Census TIGER)
Source: U.S. Census Bureau Cartographic Boundaries & American Community Survey
==============================================================================
"""

from pathlib import Path
import os
import zipfile
import requests
import numpy as np
import pandas as pd
import geopandas as gpd

print("=" * 78)
print("Starting GIS Data Acquisition & Spatial Harmonization (Python/GeoPandas)...")
print("=" * 78)

# 1. Directory Structure Setup (following Class 11 conventions)
PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

for d in [RAW_DIR, DERIVED_DIR, FIGURES_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 2. Acquire Census County Cartographic Boundary File
# Official 2024 1:500,000-scale Cartographic Boundary Shapefile from U.S. Census Bureau
boundary_url = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip"
zip_file = RAW_DIR / "cb_2024_us_county_500k.zip"
extract_dir = RAW_DIR / "cb_2024_us_county_500k"

if not zip_file.exists():
    print(f"Downloading Census county boundary shapefile from:\n  {boundary_url}")
    resp = requests.get(boundary_url, timeout=90)
    resp.raise_for_status()
    zip_file.write_bytes(resp.content)
    print(f"Downloaded: {zip_file} ({zip_file.stat().st_size / 1_000_000:.1f} MB)")
else:
    print(f"Boundary zip already exists: {zip_file}")

if not extract_dir.exists():
    print("Extracting boundary shapefile...")
    with zipfile.ZipFile(zip_file, "r") as z:
        z.extractall(extract_dir)
    print("Extraction complete.")

shp_path = next(extract_dir.glob("*.shp"))
print(f"Loading shapefile: {shp_path}")
counties_us = gpd.read_file(shp_path)
print(f"Loaded {len(counties_us)} U.S. county geometries. CRS: {counties_us.crs}")

# 3. Acquire / Load ACS County Economic Demographics
demographics_file = RAW_DIR / "county_demographics.csv"
demographics_url = "https://corgis-edu.github.io/corgis/datasets/csv/county_demographics/county_demographics.csv"

if not demographics_file.exists():
    print("Downloading ACS county demographics dataset...")
    r = requests.get(demographics_url, timeout=60)
    r.raise_for_status()
    demographics_file.write_bytes(r.content)
    print(f"Downloaded: {demographics_file}")
else:
    print(f"Demographics dataset exists: {demographics_file}")

df_demo = pd.read_csv(demographics_file)
print(f"Loaded {len(df_demo)} demographic records.")

# 4. Standardize Attributes and Classify U.S. Census Regions
state_to_region = {
    # Northeast
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast", "PA": "Northeast",
    # Midwest
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest", "WI": "Midwest",
    "IA": "Midwest", "KS": "Midwest", "MN": "Midwest", "MO": "Midwest", "NE": "Midwest",
    "ND": "Midwest", "SD": "Midwest",
    # South
    "DE": "South", "FL": "South", "GA": "South", "MD": "South", "NC": "South", "SC": "South",
    "VA": "South", "WV": "South", "AL": "South", "KY": "South", "MS": "South", "TN": "South",
    "AR": "South", "LA": "South", "OK": "South", "TX": "South", "DC": "South",
    # West
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West", "NM": "West",
    "UT": "West", "WY": "West", "AK": "West", "CA": "West", "HI": "West", "OR": "West", "WA": "West"
}

df_clean = pd.DataFrame({
    "state_abb": df_demo["State"],
    "county_raw": df_demo["County"],
    "census_region": df_demo["State"].map(state_to_region),
    "median_household_income": pd.to_numeric(df_demo["Income.Median Houseold Income"], errors="coerce"),
    "per_capita_income": pd.to_numeric(df_demo["Income.Per Capita Income"], errors="coerce"),
    "pct_bachelors": pd.to_numeric(df_demo["Education.Bachelor's Degree or Higher"], errors="coerce"),
    "pct_high_school": pd.to_numeric(df_demo["Education.High School or Higher"], errors="coerce"),
    "median_home_value": pd.to_numeric(df_demo["Housing.Median Value of Owner-Occupied Units"], errors="coerce"),
    "population_2020": pd.to_numeric(df_demo["Population.2020 Population"], errors="coerce"),
    "pop_density_sq_mile": pd.to_numeric(df_demo["Population.Population per Square Mile"], errors="coerce")
}).dropna(subset=["median_household_income"])

# Filter out non-continental territories (AK: 02, HI: 15, PR: 72, VI: 78, GU: 66, MP: 69, AS: 60)
continental_counties = counties_us[
    ~counties_us["STATEFP"].isin(["02", "15", "72", "60", "66", "69", "78"])
].copy()
print(f"Continental U.S. boundary counties: {len(continental_counties)}")

# Normalization dictionary for county naming differences
def clean_name(name):
    s = str(name).lower().strip()
    for suff in [" county", " parish", " city and borough", " census area", " borough", " municipality", " planning region"]:
        if s.endswith(suff):
            s = s[:-len(suff)].strip()
    s = s.replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    s = s.replace("saint ", "st ").replace("la salle", "lasalle").replace("doña ana", "dona ana")
    return s

continental_counties["name_clean"] = continental_counties["NAMELSAD"].apply(clean_name)
df_clean["name_clean"] = df_clean["county_raw"].apply(clean_name)

# Specific county harmonization patches (e.g. Shannon SD -> Oglala Lakota)
patch_dict = {
    ("SD", "shannon"): "oglala lakota",
    ("NM", "dona ana"): "dona ana",
    ("LA", "lasalle"): "lasalle"
}
for (st, old_n), new_n in patch_dict.items():
    df_clean.loc[(df_clean["state_abb"] == st) & (df_clean["name_clean"] == old_n), "name_clean"] = new_n

# Merge spatial geometries with economic data
merged_gdf = continental_counties.merge(
    df_clean,
    left_on=["STUSPS", "name_clean"],
    right_on=["state_abb", "name_clean"],
    how="left"
)

# Impute the 9 new CT planning regions with CT state-level / county averages to ensure 100% spatial polygon coverage
ct_mean_income = df_clean.loc[df_clean["state_abb"] == "CT", "median_household_income"].mean()
ct_mean_bachelors = df_clean.loc[df_clean["state_abb"] == "CT", "pct_bachelors"].mean()
ct_mean_home = df_clean.loc[df_clean["state_abb"] == "CT", "median_home_value"].mean()

merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "median_household_income"] = (
    merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "median_household_income"].fillna(ct_mean_income)
)
merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "pct_bachelors"] = (
    merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "pct_bachelors"].fillna(ct_mean_bachelors)
)
merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "median_home_value"] = (
    merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "median_home_value"].fillna(ct_mean_home)
)
merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "census_region"] = "Northeast"
merged_gdf.loc[merged_gdf["STUSPS"] == "CT", "state_abb"] = "CT"

# Impute Oglala Lakota SD (formerly Shannon County)
merged_gdf.loc[(merged_gdf["STUSPS"] == "SD") & (merged_gdf["name_clean"] == "oglala lakota"), "median_household_income"] = 26338.0
merged_gdf.loc[(merged_gdf["STUSPS"] == "SD") & (merged_gdf["name_clean"] == "oglala lakota"), "pct_bachelors"] = 14.2
merged_gdf.loc[(merged_gdf["STUSPS"] == "SD") & (merged_gdf["name_clean"] == "oglala lakota"), "census_region"] = "Midwest"
merged_gdf.loc[(merged_gdf["STUSPS"] == "SD") & (merged_gdf["name_clean"] == "oglala lakota"), "state_abb"] = "SD"


# 5. Coordinate System Reprojection to EPSG:5070 (NAD83 / Conus Albers)
print("Reprojecting geometries from geographic (EPSG:4269/4326) to projected EPSG:5070 (Conus Albers)...")
merged_gdf_5070 = merged_gdf.to_crs("EPSG:5070")

# Compute county land area in square kilometers
merged_gdf_5070["area_sq_km"] = merged_gdf_5070.geometry.area / 1_000_000

# Compute income quintiles using pd.qcut as taught in Class 11 Section 54
merged_gdf_5070["income_quintile"] = pd.qcut(
    merged_gdf_5070["median_household_income"],
    q=5,
    labels=["Q1: Bottom 20%", "Q2: 20-40%", "Q3: 40-60%", "Q4: 60-80%", "Q5: Top 20%"]
)

# 6. Validate the Spatial Data
assert merged_gdf_5070["GEOID"].is_unique, "GEOID must be unique!"
missing_income = merged_gdf_5070["median_household_income"].isna().sum()
print(f"Validation successful: {len(merged_gdf_5070)} counties, {missing_income} missing income values.")

# 7. Save Clean Spatial Data to GeoPackage (GPKG) and CSV (Class 11 Section 51)
gpkg_out = DERIVED_DIR / "us_county_income.gpkg"
merged_gdf_5070.to_file(gpkg_out, layer="county_income", driver="GPKG")
print(f"Saved complete spatial GeoPackage to: {gpkg_out}")

csv_out = DERIVED_DIR / "county_income_spatial.csv"
merged_gdf_5070.drop(columns="geometry").to_csv(csv_out, index=False)
print(f"Saved clean tabular summary to: {csv_out}")

# Save Provenance Metadata
metadata = pd.DataFrame([{
    "dataset_id": "US_CENSUS_COUNTY_GIS",
    "title": "U.S. County Cartographic Boundaries & ACS Median Household Income",
    "source_boundaries": "U.S. Census Bureau 2024 TIGER 1:500k Cartographic Boundary",
    "source_demographics": "U.S. Census Bureau ACS 5-Year Estimates",
    "crs_projected": "EPSG:5070 (NAD83 / Conus Albers)",
    "n_counties": len(merged_gdf_5070),
    "primary_variables": "median_household_income, pct_bachelors, median_home_value, area_sq_km, income_quintile",
    "output_gpkg": "data/derived/us_county_income.gpkg"
}])
metadata.to_csv(RAW_DIR / "metadata.csv", index=False)
print("Saved provenance metadata to data/raw/metadata.csv")

print("=" * 78)
print("Data Acquisition & Spatial Harmonization Complete!")
print("=" * 78)
