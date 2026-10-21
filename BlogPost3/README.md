# Blog Post 3: Data Visualization with the U.S. Labor Market (IPUMS CPS)

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: September 2026  
**Primary Question**: *How has labor-force participation changed across age groups?*  
**Data Source**: IPUMS Current Population Survey (CPS) Monthly Microdata (March 1994–2024) via IPUMS API (`ipumsr`)  
**Methodological Key**: Person-level Survey Weighting (`WTFINL`) & Kitagawa Shift-Share Decomposition  

---

## 1. Project Overview & Economic Motivation

The headline aggregate U.S. Labor Force Participation Rate (LFPR) in the March Basic Monthly CPS declined from 67.2% in March 2000 to 63.0% in March 2024 (-4.2 percentage points). Commentators frequently interpret this secular decline as evidence of structural economic decay or widespread worker detachment. However, examining demographic cohorts reveals substantial heterogeneity:

1. **Youth (Ages 16–24)**: Experienced a secular decline (-7.4 percentage points, from 63.6% in March 1994 to 56.2% in March 2024). In the empirical labor economics literature, researchers hypothesize that this decline is associated with human capital accumulation: rising secondary and college enrollment rates delay workforce entry rather than reflecting labor market distress.
2. **Prime-Age Workers (Ages 25–54)**: Exhibited cyclical sensitivity during recessions (reaching a post-recession low among sampled years of 81.1% in March 2014 and 81.5% in March 2021 following the sharp COVID shock), but fully rebounded to 83.7% by March 2024, matching its March 1994 benchmark (83.5%). This resilience was bolstered by prime-age female participation reaching a peak among sampled benchmark years of 78.2% in March 2024.
3. **Mature (55–64) and Older Workers (65+)**: Increased labor market attachment (+10.4 pp to 66.9% and +7.7 pp to 19.9%, respectively). Leading hypotheses in the literature attribute this trend to the structural transition from defined-benefit pensions to defined-contribution 401(k) plans, increases in the Social Security Full Retirement Age, improvements in health and longevity, and growth in less physically demanding service-sector jobs.
4. **The Demographic Composition Paradox**: The aggregate LFPR decline is predominantly an accounting consequence of the massive Baby Boom generation aging into older age brackets with naturally lower participation rates, rather than a general withdrawal from work.

---

## 2. Directory Structure

The project adheres to the standardized reproducible folder structure using `library(here)`:

```text
3/
├── README.md                                  # Comprehensive replication guide and documentation
├── BlogPost3.qmd                              # Quarto source document for Blog Post 3
├── BlogPost3.html                             # Rendered standalone HTML publication
├── BlogPost3.pdf                              # Standalone compiled PDF publication
├── code/
│   ├── 01_acquire_ipums_cps.R                 # Extract validation, DDI Codebook XML parsing, & provenance logging
│   └── 02_clean_and_visualize.R               # Full wrangling, shift-share decomposition, & 3 publication figures
├── data/
│   ├── raw/
│   │   ├── cps_00002.xml                      # Formal IPUMS CPS DDI 2.5 Codebook XML
│   │   ├── cps_00002.csv.gz                   # IPUMS CPS microdata extract (1.12M rows, WTFINL weights)
│   │   └── metadata.csv                       # Provenance tracking (source, timestamp, sample universe)
│   └── derived/
│       ├── cps_lfp_clean.csv                  # Cleaned multi-year participation dataset
│       ├── cps_lfp_gender_age.csv             # Gender breakdown within prime-age and mature cohorts
│       ├── cps_educ_gradient_2024.csv         # Educational gradient across cohorts in 2024
│       └── cps_shift_share_decomposition.csv  # Kitagawa shift-share decomposition dataset
└── results/
    ├── figures/
    │   ├── fig1_lfp_trends_by_age.png          # Figure 1: 30-Year Trends Across Age Brackets
    │   ├── fig2_demographic_heterogeneity.png  # Figure 2: Gender Dynamics & Educational Gradient
    │   └── fig3_shift_share_decomposition.png  # Figure 3: Shift-Share Demographic Decomposition
    └── tables/
        ├── tbl_lfp_summary_by_age.csv          # Multi-year summary of LFPR by age bracket
        ├── tbl_unweighted_vs_weighted.csv      # Unweighted vs. WTFINL-weighted comparison (2024)
        └── tbl_shift_share_decomposition.csv   # Exact Kitagawa decomposition (2000 vs. 2024)
```

---

## 3. IPUMS CPS Microdata & Survey Weighting

### Data Acquisition via IPUMS API:
Microdata are downloaded directly from IPUMS CPS via `ipumsr` using an `IPUMS_API_KEY` stored in `.Renviron`. The extract request queries March Basic Monthly samples across 9 benchmark years (1994, 2000, 2004, 2008, 2010, 2014, 2018, 2021, 2024), covering 1,124,130 individual person records. If local extract files (`cps_*.xml` and `cps_*.csv.gz`) are already present in `data/raw/`, `code/01_acquire_ipums_cps.R` discovers and validates them without requiring an API key.

### Variable Definitions (from `cps_00002.xml`):
- `YEAR`: Survey year (1994–2024).
- `MONTH`: Survey month (March).
- `WTFINL`: Final person-level survey weight.
- `AGE`: Age in single years (Raw extract universe: all persons; analysis filters to civilian noninstitutional population aged 16+).
- `SEX`: 1 = Male, 2 = Female.
- `EDUC`: Educational attainment category.
- `EMPSTAT`: Employment status. Detailed codes in dataset:
  - `10`, `12`: Employed (`10` = At work; `12` = Has job, not at work last week).
  - `21`, `22`: Unemployed (`21` = Experienced worker; `22` = New worker).
  - `32`, `34`, `36`: Not in labor force (`32` = Unable to work; `34` = Other; `36` = Retired).
  - `00`, `01`: NIU / Armed Forces (out-of-universe for civilian labor force).
- `LABFORCE`: 1 = Not in Labor Force, 2 = In Labor Force.

### Survey Weighting Formula:
Because the CPS uses a complex stratified multistage probability design, survey weights are essential to represent the target U.S. civilian noninstitutional population rather than unweighted sample counts:

$$\text{LFPR}_{\text{weighted}} = \frac{\sum_{i=1}^n \text{WTFINL}_i \cdot \mathbb{I}(\text{LABFORCE}_i = 2)}{\sum_{i=1}^n \text{WTFINL}_i}$$

Differences between unweighted sample proportions and weighted population estimates arise from differential sampling probabilities, nonresponse adjustments, and post-stratification to Census population controls. Failing to apply weights understates aggregate participation by **2.4 percentage points** (60.6% unweighted vs. 63.0% weighted in March 2024) because older, retired individuals are overrepresented in the unweighted sample relative to the target population (26.6% sample share vs. 22.1% population share).

### Shift-Share Demographic Accounting Decomposition (2000 vs. 2024):
To decompose the multi-decade change in aggregate LFPR between March 2000 (baseline peak) and March 2024:

$$\Delta \text{LFPR} = \underbrace{\sum_g \frac{p_{g0} + p_{g1}}{2} \cdot \Delta \omega_g}_{\text{Demographic Aging / Composition Effect (-4.70 pp)}} + \underbrace{\sum_g \frac{\omega_{g0} + \omega_{g1}}{2} \cdot \Delta p_g}_{\text{Within-Cohort Behavioral Rate Effect (+0.51 pp)}}$$

- **Midpoint Composition Effect**: **-4.70 pp** (demographic aging accounts for **112.2%** of the net -4.19 pp decline).
- **Midpoint Within-Group Rate Effect**: **+0.51 pp** (changes in age-specific participation rates contributed +0.51 percentage points using average population shares).
- **Fixed 2000 Age Shares Counterfactual**: If the age distribution had remained fixed at its 2000 levels, applying 2024 age-specific participation rates ($\sum_g \omega_{g,2000} p_{g,2024}$) yields **67.31%**, an increase of **+0.08 percentage points** over the 2000 baseline of 67.23%.

Note: This is an accounting decomposition separating demographic weights from rate changes; it does not isolate causal effects of aging.

---

## 4. Replication Instructions

### Step 0: Install Required R Packages
Ensure R (>= 4.2) is installed. Install all required CRAN packages:

```r
install.packages(c(
  "here",
  "readr",
  "dplyr",
  "tidyr",
  "ggplot2",
  "scales",
  "forcats",
  "knitr",
  "ipumsr",
  "xml2"
))
```

### Step 1: Configure IPUMS API Key (Only Required if Downloading Fresh Data)
If downloading data from scratch, obtain an API key from [IPUMS CPS](https://cps.ipums.org/cps/) and add it to your `~/.Renviron` or local project `.Renviron`:
```bash
IPUMS_API_KEY="your_api_key_here"
```
*(If extract files already exist in `data/raw/`, the acquisition script will validate local files without requiring an API key).*

### Step 2: Validate Extract Files & Schema
```bash
Rscript code/01_acquire_ipums_cps.R
```
*Output*: Discovers extract files, validates DDI Codebook XML, logs provenance without overwriting original access timestamps, and conducts preliminary sample audit assertions. Full microdata cleaning across all 1.12M rows is conducted in the next step.

### Step 3: Run Microdata Cleaning, Decomposition & Visualizations
```bash
Rscript code/02_clean_and_visualize.R
```
*Output*: Reads full 1.12M raw microdata rows, filters civilian adults aged 16+, computes survey-weighted estimates, executes the Kitagawa shift-share decomposition, exports summary tables to `results/tables/`, and generates three 300-DPI publication figures in `results/figures/`.

### Step 4: Render Quarto Publication
Use the portable Quarto CLI commands:

```bash
# Render self-contained HTML publication
quarto render BlogPost3.qmd --to html

# Render PDF publication (requires a LaTeX distribution such as TinyTeX)
quarto render BlogPost3.qmd --to pdf
```

---

## 5. References and Data Citation

- **IPUMS CPS Citation**: Sarah Flood, Miriam King, Renae Rodgers, Steven Ruggles, J. Robert Warren, Daniel Backman, Etienne Breton, Grace Cooper, Julia A. Rivera Drew, Stephanie Richards, David Van Riper, and Kari C. W. Williams. *IPUMS CPS: Version 13.0 [dataset]*. Minneapolis, MN: IPUMS, 2025. https://doi.org/10.18128/D030.V13.0.
- **Underlying Data Providers**: Microdata originate from the Current Population Survey, collected jointly by the **U.S. Census Bureau** and the **U.S. Bureau of Labor Statistics (BLS)**.
