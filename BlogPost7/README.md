# Blog Post 7: Where Did the Jobs Go? Inside America's Uneven Post-2020 Recovery

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: October 24, 2026  
**Primary Question**: *When America went back to work after 2020, did states that recovered their jobs faster also see faster wage growth? Or did pay and hiring move on completely different tracks?*  
**Data Sources**: Federal Reserve Economic Data (FRED) / U.S. Bureau of Labor Statistics (BLS)  
**Methodological Key**: Class 14 interactive data visualization in R (`plotly`, `ggplot2`, `dplyr`, `htmlwidgets`, `scales`, `knitr`), 2019-indexation, and dynamic four-quadrant trajectory mapping.

---

## 1. Project Overview & Empirical Findings

This project investigates the geographic and dimensional heterogeneity of the U.S. post-2020 labor market recovery across 14 representative states spanning four economic profiles:
1. **Tourism & Leisure Dependent**: Nevada (NV), Florida (FL), Hawaii (HI)
2. **Tech & Finance Hubs**: California (CA), New York (NY), Washington (WA)
3. **Energy & Manufacturing Anchors**: Texas (TX), Ohio (OH), Pennsylvania (PA)
4. **Sunbelt & High Inflow Destinations**: Arizona (AZ), Georgia (GA), Colorado (CO), North Carolina (NC), Virginia (VA)

### Key Empirical Takeaways:
1. **Labor Market Decoupling**: Employment recovery and wage growth were decoupled early on. In 2020, 100% of states occupied the **Top-Left Quadrant (Wage-Led Recovery)**, where wages escalated while headcounts remained depressed.
2. **2021: Persistent Uneven Recovery**: By 2021, on an annual-average basis, only two states (Arizona at 100.9 jobs and North Carolina at 100.3 jobs) had broken into the **Top-Right Quadrant (Dual Recovery)**. Bellwethers like Texas (99.3 jobs, 108.8 wages) and Florida (99.5 jobs, 109.5 wages) remained in the wage-led quadrant before crossing into dual expansion in 2022, while Hawaii ($Emp = 89.1$, $Wage = 113.0$) and New York ($Emp = 92.6$, $Wage = 108.9$) suffered persistent employment deficits.
3. **Regional Realignment**: By 2023, 12 of the 14 states entered the Dual Recovery regime, led by the Sunbelt (Texas at 108.6 jobs and 120.3 wages; Florida at 108.8 jobs and 121.7 wages), while New York ($99.2$) and Hawaii ($96.0$) still lagged pre-pandemic employment baselines.

---

## 2. Directory Structure & Data Vintage

```text
7/
├── data/
│   ├── raw/                                  # Raw CSV extracts queried from FRED API
│   │   ├── PAYEMS.csv, UNRATE.csv, ...       # National benchmark series
│   │   ├── {ST}NA.csv, {ST}UR.csv, ...       # State employment and unemployment series
│   │   ├── SMU{FIPS}000000500000003.csv      # State average hourly earnings series
│   │   ├── states_metadata.csv               # Permanent metadata: FIPS, name, cluster mapping
│   │   └── acquisition_summary.csv           # Download audit log
│   └── processed/
│       ├── state_labor_monthly_panel.csv     # Harmonized monthly panel (2019-01 to 2026-09)
│       └── state_labor_annual_panel.csv      # Annual panel with quadrant classifications
├── code/
│   ├── 01_fetch_fred_data.R                  # Queries FRED REST API via FRED_API_KEY (optional)
│   ├── 02_clean_and_process.R                # Harmonization, 2019-indexation, validation assertions
│   └── 03_build_visualizations.R             # Standalone Plotly HTMLs and 300-DPI PNG exports
├── results/
│   ├── figures/
│   │   ├── view1_timeseries_interactive.html # Standalone View 1: Plotly time series widget
│   │   ├── view2_quadrant_scatter_interactive.html # Standalone View 2: Plotly quadrant scatter widget
│   │   ├── fig1_timeseries_static_fallback.png # High-res static fallback export for View 1
│   │   └── fig2_quadrant_static_fallback.png   # High-res static fallback export for View 2
│   └── tables/
│       ├── table1_state_summary_stats.csv    # State summary metrics (2021 vs. 2023)
│       └── table2_quadrant_distribution_by_year.csv # Cross-state transition matrix (all 4 quadrants)
├── BlogPost7.qmd                             # Main Quarto source document (~1,109 words)
├── BlogPost7.html                            # Compiled self-contained HTML publication
└── README.md                                 # Replication instructions and data documentation
```

### Data Vintage vs. Analysis Scope
- **Data Acquisition Vintage**: All series were extracted from FRED in **October 2026**. The processed master monthly panel (`state_labor_monthly_panel.csv`) preserves all 92 available historical monthly observations per entity from January 2019 through September 2026. Note on calendar vintage: The employment and earnings series contain observations for October 2025, whereas the national and state unemployment-rate series do not. Because the data-processing pipeline uses inner joins to create a harmonized panel, October 2025 is excluded from the processed dataset. This gap does not affect the 2019–2024 analysis, for which all monthly observations are complete.
- **Analyzed Research Period**: The blog post narrative, Table 1 benchmarks, and Figure 1 deliberately focus on the complete 6-year post-pandemic cycle (**January 2019 – December 2024**). Subsequent observations (2025–2026) are filtered at the visualization stage to avoid partial-year distortions while remaining accessible in the master dataset for longitudinal extensions.

---

## 3. Replication Protocol

### Step 1: Software Requirements & Dependencies

Ensure **R (>= 4.2.0)** and **Quarto CLI (>= 1.4)** are installed. Install required R packages via:
```bash
R -e 'install.packages(c("readr", "dplyr", "tidyr", "jsonlite", "lubridate", "ggplot2", "plotly", "htmlwidgets", "scales", "ggrepel", "knitr"), repos="https://cloud.r-project.org")'
```

### Step 2: Standard Offline Replication (Default — No API Key Required)
All raw FRED series and metadata are pre-downloaded and bundled in `data/raw/`. To reproduce the analysis and compile the publication without an API key, run scripts 02 and 03 directly:

```bash
# 1. Harmonize data, index to 2019 baselines, and execute validation checks
Rscript 7/code/02_clean_and_process.R

# 2. Build standalone Plotly HTML widgets and fallback PNG figures
Rscript 7/code/03_build_visualizations.R

# 3. Render publication documents via native Quarto CLI
quarto render 7/BlogPost7.qmd --to html
quarto render 7/BlogPost7.qmd --to pdf
```
*(If already inside directory `7/`, execute `quarto render BlogPost7.qmd --to html` and `--to pdf`)*.

### Step 3: Optional Fresh Data Acquisition from FRED (Requires API Key)
If you wish to re-query the FRED API from scratch:
1. Add your FRED API key to `~/.Renviron`:
   ```bash
   echo 'FRED_API_KEY="your_api_key_here"' >> ~/.Renviron
   ```
2. *(Optional)* To force a fresh download, remove only the cached data series without deleting the static `states_metadata.csv` table:
   ```bash
   rm -f 7/data/raw/PAYEMS.csv 7/data/raw/UNRATE.csv 7/data/raw/CES*.csv 7/data/raw/*NA.csv 7/data/raw/*UR.csv 7/data/raw/SMU*.csv
   ```
3. Execute the fetch script:
   ```bash
   Rscript 7/code/01_fetch_fred_data.R
   ```
   *(Note: If raw datasets are already present in `data/raw/`, `01_fetch_fred_data.R` safely detects existing files and runs in offline mode without throwing fatal errors even if no key is configured)*.

