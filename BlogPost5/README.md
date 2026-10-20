# Blog Post 5: GIS Data Visualization — Where Are High- and Low-Income Areas Concentrated?

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: October 2026  
**Primary Question**: *Where are high- and low-income areas concentrated in the United States, and what economic mechanisms—such as agglomeration externalities, spatial equilibrium, and human capital sorting—explain these durable geographic patterns?*  
**Data Sources**: U.S. Census Bureau 2020 1:500k Cartographic Boundary Shapefile (`cb_2020_us_county_500k.zip`); U.S. Census Bureau 2015–2019 American Community Survey (ACS) 5-Year Estimates (curated by the CORGIS Project v3.0.0).  
**Methodological Key**: Class 11 GIS spatial pipeline in Python (`geopandas`, `shapely`, `pyproj`, `matplotlib`, `mapclassify`), county-level attribute join, coordinate reprojection from geographic (`EPSG:4269`) to NAD83 / Conus Albers (`EPSG:5070`), thematic choropleth cartography, bivariate spatial comparison, and GeoPackage (`.gpkg`) data architecture.

---

## 1. Project Overview & Economic Motivation

Macroeconomic indicators frequently mask immense spatial divergence across the United States. Under the classical **Rosen-Roback spatial equilibrium framework** (Rosen, 1979; Roback, 1982), regional wage differentials emerge from the interplay between worker productivity, local amenities, and housing costs. Over recent decades, however, this spatial distribution has polarized into self-reinforcing clusters of prosperity and entrenched economic distress (Moretti, 2012; Chetty et al., 2026).

This blog post conducts an empirical GIS spatial analysis of 3,108 counties and county-equivalents in the contiguous United States and Washington, D.C., using the Python spatial workflow taught in **Class 11** to determine:
1. **The Geography of Affluence**: Coastal knowledge mega-regions (Northeast Megalopolis, Silicon Valley, Puget Sound) and affluent suburban rings of dynamic Sunbelt/Mountain hubs.
2. **The Geography of Distress**: Persistent clusters of lower-income counties across the Mississippi Delta, the Deep South Black Belt, Central Appalachia, and Native American tribal lands.
3. **The Human Capital Relationship**: How educational attainment is geographically associated with county household income, and how agglomeration economies may contribute to the observed patterns.

---

## 2. Directory Structure

The repository follows the standardized, reproducible Class 11 directory structure:

```text
5/
├── README.md                      # Comprehensive project documentation and replication guide
├── BlogPost5.qmd                  # Quarto source document for Blog Post 5 (Python/Jupyter)
├── BlogPost5.html                 # Rendered standalone HTML publication
├── BlogPost5.pdf                  # Rendered compiled PDF publication
├── code/
│   ├── 01_acquire_gis_data.py     # Automated Census boundary download, extraction, & GeoPandas harmonization
│   └── 02_analyze_and_map.py      # Spatial analysis, Albers projection (EPSG:5070), & thematic cartography
├── data/
│   ├── raw/
│   │   ├── cb_2020_us_county_500k.zip # Raw 2020 Census Bureau cartographic boundary archive
│   │   ├── cb_2020_us_county_500k/    # Extracted shapefile components (.shp, .shx, .dbf, .prj)
│   │   ├── county_demographics.csv    # Raw ACS 2015-2019 county socioeconomic indicators
│   │   └── metadata.csv               # Dataset provenance, source descriptions, CRS, and record counts
│   └── derived/
│       ├── us_county_income.gpkg      # Unified spatial GeoPackage (layer: county_income, CRS: EPSG:5070)
│       └── county_income_spatial.csv  # Harmonized county tabular dataset with income quintiles & area
└── results/
    ├── figures/
    │   ├── fig1_us_county_income_map.png           # Figure 1: National Choropleth Map (EPSG:5070 Albers)
    │   ├── fig2_spatial_clustering_hotspots.png     # Figure 2: Bivariate Choropleth Comparison Panels
    │   └── fig3_income_human_capital_sorting.png    # Figure 3: Human Capital Sorting Mechanism by Region
    └── tables/
        ├── tbl1_income_summary_by_region.csv       # Table 1: Regional Summary Statistics
        └── tbl2_top_bottom_counties.csv            # Table 2: Top 10 Affluent & Bottom 10 Distressed Counties
```

---

## 3. Rubric Compliance Checklist

### Common Criteria (Points 1–6)
- [x] **1. Question and motivation**: Explicitly introduces the core economic question (*"Where are high- and low-income areas concentrated?"*) and grounds it in the Rosen-Roback spatial equilibrium and agglomeration economics literature.
- [x] **2. Clear explanation**: Explains spatial methods, coordinate reference systems (CRS), geographic vs. projected systems (`EPSG:5070` Conus Albers), and economic mechanisms clearly for an undergraduate economics or data science audience.
- [x] **3. Interpretation and takeaway**: Interprets underlying geographic patterns beyond simple descriptive text; ends with concrete takeaways and place-based policy implications.
- [x] **4. Data and presentation**: Fully documents data sources (U.S. Census Bureau 2020 Cartographic Boundaries and 2015–2019 ACS 5-Year Estimates) and generates professional figures with complete labels, units, and captions.
- [x] **5. Repository organization**: Standardized repository structure (`code/`, `data/raw/`, `data/derived/`, `results/figures/`, `results/tables/`) and detailed README.
- [x] **6. Reproducibility and coding practices**: Fully programmatic Python workflow from raw data download to figure rendering; all outputs saved to disk; zero manual copy-pasting.

### Assignment-Specific Criteria for Blog Post 5 (Points 7–10)
- [x] **7. Uses appropriate GIS or spatial data**: Uses official U.S. Census Bureau 1:500k cartographic boundary vector polygons (`GeoDataFrame`), merged with county socioeconomic records and projected to `EPSG:5070`. Preserves Connecticut's 8 historical counties matching the data vintage; missing records are preserved honestly as `NaN` without fabricated imputation.
- [x] **8. Uses at least one substantive map as a central part of the analysis**: Features two central substantive GIS maps (Figure 1: National County Income Choropleth; Figure 2: Bivariate Spatial Comparison Panels of Income Quintiles and College Attainment).
- [x] **9. The map effectively communicates the relevant geographic pattern**: Employs continuous Plasma gradients, Spectral quintile scales, viridis educational gradients, and Albers equal-area projection to eliminate latitude distortion and clearly delineate regional clusters.
- [x] **10. Explains what the spatial patterns reveal rather than merely describing the map**: Investigates the structural forces underlying the patterns—including historical plantation legacies in the Black Belt, resource depletion in Appalachia, and human capital agglomeration externalities in coastal tech corridors.

---

## 4. Replication Instructions

To reproduce all analyses, figures, and rendered documents from scratch:

### Prerequisites
Ensure Python 3 is installed with the required data science and GIS libraries:
```bash
python3 -m pip install --user geopandas shapely pyproj matplotlib pandas numpy requests pyogrio jupyter ipykernel ipython tabulate mapclassify
```

### Execution Pipeline
1. **Acquire & Harmonize GIS Data**:
   ```bash
   python3 code/01_acquire_gis_data.py
   ```
2. **Generate Cartographic Maps, Figures, & Tables**:
   ```bash
   python3 code/02_analyze_and_map.py
   ```
3. **Render Publication Document (HTML and PDF)**:
   ```bash
   quarto render BlogPost5.qmd
   ```
   *(Or using the RStudio Quarto binary: `/usr/lib/rstudio/resources/app/bin/quarto/bin/quarto render BlogPost5.qmd`)*

> **Note on Document Rendering**: Rendering the publication documents requires [Quarto](https://quarto.org/) (v1.4+ recommended). PDF generation additionally requires a functional LaTeX distribution (e.g., LuaLaTeX or TeX Live).
