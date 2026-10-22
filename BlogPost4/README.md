# Blog Post 4: How Inflation and Unemployment Have Evolved Together

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: October 2026  
**Primary Question**: *How have inflation and unemployment evolved together in the United States, and why has their empirical relationship shifted from the classic downward-sloping Phillips Curve to 1970s stagflation, a "flat" curve during the Great Moderation, and the post-COVID inflation-unemployment puzzle?*  
**Data Source**: Federal Reserve Economic Data (FRED), Federal Reserve Bank of St. Louis  
**Methodological Key**: Programmatic time-series acquisition, economically meaningful transformations (YoY inflation, core vs. headline price indices, CBO natural rate slack gaps, and inflation acceleration), and regime-dependent econometric modeling.

---

## 1. Project Overview & Economic Motivation

The **Phillips Curve**—the relationship between inflation and unemployment—is the foundational concept underlying macroeconomic stabilization policy and central banking. Under the Humphrey-Hawkins Full Employment and Balanced Growth Act of 1978, the Federal Reserve is legally mandated to pursue **maximum sustainable employment** and **stable prices**.

In the 1960s, early Keynesian economists (Samuelson & Solow, 1960) posited that policymakers faced an exploitable, stable downward-sloping trade-off: lower unemployment could be permanently purchased at the cost of modest inflation. However, over the subsequent 65 years, this simple relationship repeatedly collapsed, shifted, and transformed:

1. **1970s Stagflation**: Simultaneous double-digit inflation and high unemployment destroyed the naive Phillips Curve, confirming the Friedman-Phelps (1968) critique that rational price setters adapt their expectations.
2. **The Great Moderation (1984–2007)**: Central bank credibility under Volcker and Greenspan firmly anchored inflation expectations near 2%, causing the empirical Phillips Curve to appear virtually "flat."
3. **The Post-GFC Sluggish Expansion (2008–2019)**: Despite unemployment falling from 10.0% to 3.5%, inflation persistently failed to rise above the Fed's 2% target.
4. **The Post-COVID Puzzle (2020–2024)**: Following the pandemic disruption, inflation surged to a 40-year peak of 9.1% in June 2022, only to rapidly decelerate to ~2.5% in 2023–2024 while unemployment remained remarkably low (~4%)—an episode termed the **"immaculate disinflation."**

This project demonstrates that the Phillips Curve is **regime-dependent**. While the accelerationist model ($\Delta \pi_t = -\beta(u_t - u_t^*) + \epsilon_t$) successfully captures historical episodes like the 1970s stagflation ($R^2 = 0.484$), our empirical results show it also encounters severe limits in the modern post-2008 and post-pandemic eras ($R^2 = 0.004$). These findings highlight why real-world policymakers cannot rely on static, single-variable rules.

---

## 2. Directory Structure

The repository follows a clean, standardized, and fully reproducible structure:

```text
4/
├── README.md                      # Comprehensive project documentation and replication guide
├── BlogPost4.qmd                  # Quarto source document for Blog Post 4
├── BlogPost4.html                 # Rendered standalone HTML publication
├── BlogPost4.pdf                  # Rendered standalone compiled PDF publication
├── code/
│   ├── 01_acquire_fred_data.R     # Automated programmatic data acquisition & provenance logging
│   └── 02_clean_and_visualize.R   # Economic transformations, econometric modeling, & figure generation
├── data/
│   ├── raw/
│   │   ├── fred_unrate.csv        # Raw monthly civilian unemployment rate (BLS)
│   │   ├── fred_cpiaucsl.csv      # Raw monthly CPI: all items (BLS)
│   │   ├── fred_cpilfesl.csv      # Raw monthly Core CPI: less food and energy (BLS)
│   │   ├── fred_nrou.csv          # Raw quarterly natural rate of unemployment / NAIRU (CBO)
│   │   ├── fred_usrec.csv         # Raw monthly NBER recession indicators (NBER)
│   │   └── metadata.csv           # Detailed provenance metadata (IDs, URLs, timestamps)
│   └── derived/
│       └── macro_clean.csv        # Harmonized monthly dataset with computed inflation, gaps, and eras
└── results/
    ├── figures/
    │   ├── fig1_macro_historical_timeline.png  # Figure 1: 65-Year Dual Timeline with NBER Recessions
    │   ├── fig2_phillips_curve_by_era.png      # Figure 2: Phase-Space Regimes & Directional Loops
    │   └── fig3_expectations_augmented_slack.png # Figure 3: Accelerationist Curve & COVID-19 Trajectory
    └── tables/
        ├── tbl_macro_summary_by_era.csv        # Summary statistics by macroeconomic regime
        └── tbl_phillips_curve_regressions.csv  # Econometric regression results across specifications
```

---

## 3. Data Sources & Provenance

All series are acquired directly from the Federal Reserve Bank of St. Louis (FRED):

| Series ID | Concept / Description | Source Agency | Frequency | Units |
| :--- | :--- | :--- | :---: | :--- |
| `UNRATE` | Civilian Unemployment Rate (U-3) | BLS | Monthly | Percent, SA |
| `CPIAUCSL` | Consumer Price Index for All Urban Consumers: All Items | BLS | Monthly | Index 1982-1984=100, SA |
| `CPILFESL` | Consumer Price Index: Less Food & Energy (Core CPI) | BLS | Monthly | Index 1982-1984=100, SA |
| `NROU` | Noncyclical Rate of Unemployment (Natural Rate / NAIRU) | CBO | Quarterly | Percent |
| `USREC` | NBER based Recession Indicators for the United States | NBER | Monthly | +1 or 0 Binary Flag |

Detailed metadata, including download timestamps and source URLs, are recorded in `data/raw/metadata.csv`.

---

## 4. Economically Meaningful Transformations

1. **Year-over-Year (YoY) Inflation Rate**:
   $$\pi_t = \left(\frac{\text{CPI}_t - \text{CPI}_{t-12}}{\text{CPI}_{t-12}}\right) \times 100$$
   Eliminates high-frequency monthly volatility and seasonal noise, reflecting how households and central bankers assess price stability.
2. **Core vs. Headline Inflation**:
   Core CPI excludes volatile food and energy components, allowing the analysis to distinguish temporary supply-side price spikes (e.g., 1973 oil embargo, 2022 Ukraine war) from persistent demand-pull pressures.
3. **Labor Market Slack (The Unemployment Gap)**:
   $$\text{Gap}_t = u_t - u_t^*$$
   Measures deviation from the CBO's time-varying Natural Rate of Unemployment (interpolated to monthly frequency). Negative values signify an overheated labor market ($u < u^*$).
4. **Inflation Acceleration**:
   $$\Delta \pi_t = \pi_t - \pi_{t-12}$$
   Measures whether inflation is speeding up or slowing down, directly testing the Friedman-Phelps accelerationist hypothesis.
5. **Macroeconomic Eras**:
   - `1960–1969`: Classic Phillips Curve (Kennedy-Johnson expansion)
   - `1970–1983`: Stagflation, Oil Supply Shocks & Volcker Tightening
   - `1984–2007`: The Great Moderation & Anchored Expectations
   - `2008–2019`: Post-GFC Sluggish Expansion & the "Flat" Curve
   - `2020–2024`: Pandemic Shock & the "Immaculate Disinflation"

---

## 5. Summary of Key Findings

1. **The Classic Slope (1960s)**: Strongly negative and statistically significant ($\hat{\beta} = -1.10, R^2 = 0.651, p < 10^{-28}$).
2. **The Stagflation Collapse (1970–1983)**: The naive slope vanished ($\hat{\beta} = -0.16, R^2 = 0.007, p = 0.291$), but the **accelerationist model** accounted for nearly half the variance ($\hat{\beta} = -1.34, R^2 = 0.484, p < 10^{-24}$).
3. **The Flat Curve (1984–2019)**: The slope flattened to near-zero ($\hat{\beta} = -0.08$), reflecting firmly anchored 2% inflation expectations.
4. **The Pandemic Cycle (2020–2024)**: Traced a pronounced counter-clockwise loop. Inflation surged to 9.1% amid reopening bottlenecks, but fell back to ~2.5% without a severe recession. However, our simple accelerationist model collapses during this period ($R^2 = 0.004$), proving that pandemic inflation dynamics cannot be reduced solely to past inflation and domestic labor slack.
5. **Full Sample Synthesis (1960–2024)**: While the pooled naive model produces a meaningless positive slope ($\hat{\beta} = +0.10, R^2 = 0.004$), the accelerationist model yields a statistically robust negative relationship ($\hat{\beta} = -0.43, R^2 = 0.115, p = 2.38 \times 10^{-22}$) driven primarily by historical episodes, cautioning that real-world trade-offs are highly regime-dependent.

---

## 6. Replication Instructions

To reproduce all datasets, tables, figures, and publication documents from scratch:

### Prerequisites:
Make sure R is installed along with the required libraries:
```r
install.packages(c("here", "readr", "dplyr", "tidyr", "ggplot2", "scales", "knitr", "zoo", "patchwork"))
```

### Execution Pipeline:
1. **Acquire FRED Datasets Programmatically**:
   ```bash
   Rscript code/01_acquire_fred_data.R
   ```
   *Output*: Downloads 5 series to `data/raw/` and records `data/raw/metadata.csv`.

2. **Clean Data, Estimate Models, and Generate Figures**:
   ```bash
   Rscript code/02_clean_and_visualize.R
   ```
   *Output*: Generates `data/derived/macro_clean.csv`, 2 summary tables in `results/tables/`, and 3 high-resolution figures in `results/figures/`.

3. **Render Quarto Blog Post**:
   ```bash
   /usr/lib/rstudio/resources/app/bin/quarto/bin/quarto render BlogPost4.qmd
   ```
   *Output*: Generates `BlogPost4.html` (interactive, self-contained standalone HTML) and `BlogPost4.pdf` (compiled publication PDF).
