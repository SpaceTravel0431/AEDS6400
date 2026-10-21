# Blog Post 6: Matching Parents and Children with SQL in Python

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: October 19, 2026  
**Primary Question**: *How can relational SQL operations within Python be leveraged to track family lineages in longitudinal panel data, estimate the Intergenerational Elasticity (IGE) of economic status, and empirically diagnose classic econometric pitfalls such as attenuation bias and life-cycle bias?*  
**Data Source**: Panel Study of Income Dynamics (PSID), Survey Research Center, Institute for Social Research, University of Michigan (1968–2023 Cross-Year Extract `J366413`).  
**Methodological Key**: Class 12 SQL workflow in Python (`sqlite3`, `pandas`, `statsmodels`), database normalization, composite primary/foreign key self-joins, multi-year window aggregation (`GROUP BY`, `AVG()`), and econometric OLS estimation with cluster-robust standard errors.

---

## 1. Project Overview & Economic Motivation

Measuring the degree to which economic advantage is transmitted across generations is central to public economics, labor economics, and social mobility research (Becker & Tomes, 1979; Solon, 1992, 1999; Chetty et al., 2014). The canonical econometric model parameterizes intergenerational mobility via the **Intergenerational Elasticity (IGE)**, $\beta$:
$$\ln(Y_{i}^{\text{child}}) = \alpha + \beta \ln(Y_{i}^{\text{parent}}) + \varepsilon_i$$
where $\beta$ captures the elasticity of offspring income with respect to parental income (often interpreted as an index of intergenerational economic persistence).

However, estimating $\beta$ in applied research presents severe computational and econometric hurdles:
1. **Lineage Linkage in Complex Panel Data**: Household survey respondents transition from dependent children into independent family heads over decades. Tracking family trees requires relational querying over longitudinal identifiers.
2. **Attenuation Bias (Transitory Income Shocks)**: Observing parental family income in a single snapshot year introduces classical errors-in-variables (CEV) due to transitory unemployment, bonuses, or illness, biasing OLS estimates downward toward zero.
3. **Life-Cycle Bias**: Offspring observed early in their careers (ages 25–32) have not yet realized their permanent lifetime earnings trajectory, particularly high-education individuals whose earnings profiles steepen with age (Haider & Solon, 2006; Grawe, 2006).

This tutorial blog post provides an end-to-end, reproducible guide demonstrating how **SQL within Python** (`sqlite3`) solves the data wrangling challenge, and empirically illustrates how multi-year averaging and age-specific measurement mitigate attenuation and life-cycle biases using 47,746 PSID individuals and 3,755 matched parent-child pairs.

---

## 2. Directory Structure

This project follows the strict reproducibility and file organization standards of AEDS 6400:

```text
6/
├── data/
│   ├── J366413.csv               # Raw extract from PSID Data Center (47,746 rows, 52 variables)
│   ├── J366413.xlsx              # Original downloaded Excel workbook
│   ├── J366413_codebook.html     # Official PSID variable codebook & documentation
│   ├── J366413_labels.txt        # Variable definition labels
│   ├── J366413.zip               # Original download archive
│   └── psid_intergen.db          # Relational SQLite database generated programmatically
├── code/
│   ├── 01_build_database.py      # Cleans raw extract and builds relational SQLite schema
│   ├── 02_sql_queries.py         # Demonstrates SELECT, SELF-JOIN, and GROUP BY aggregations
│   └── 03_ige_analysis.py        # Estimates IGE models, life-cycle splits, and exports figures/tables
├── results/
│   ├── figures/
│   │   ├── fig1_single_vs_multiyear_ige.png      # Scatter & OLS comparison: Single vs Multi-Year
│   │   ├── fig2_lifecycle_bias.png               # Age-cohort gradient demonstrating life-cycle bias
│   │   └── fig3_attenuation_bias_comparison.png  # Bar plot of IGE attenuation recovery
│   └── tables/
│       ├── ige_regression_results.csv            # Empirical regression output table
│       ├── lifecycle_bias_by_age.csv             # Subgroup estimates across age bins
│       └── robustness_results.csv                # Robustness and household validation table
├── BlogPost6.qmd                 # Main Quarto source document (Tutorial & empirical analysis)
├── BlogPost6.html                # Compiled self-contained HTML publication
├── BlogPost6.pdf                 # Compiled publication-ready PDF report
└── README.md                     # Replication instructions and documentation
```

---

## 3. Replication Instructions

All analysis is 100% reproducible directly from the command line using standard Python data science libraries.

### Prerequisites
Ensure Python 3.9+ and the standard scientific environment are installed:
```bash
pip install pandas numpy statsmodels matplotlib seaborn tabulate ipykernel
python3 -m ipykernel install --user --name python3 --display-name "Python 3"
```

Ensure Quarto CLI is installed and available on PATH:
```bash
quarto --version
```

### Step-by-Step Reproduction

1. **Build the SQLite Relational Database**:
   ```bash
   python3 code/01_build_database.py
   ```
   *Reads `data/J366413.csv`, normalizes the data into `individuals` and `annual_income` tables, indexes primary/foreign keys, and outputs `data/psid_intergen.db`.*

2. **Verify SQL Operations & Queries**:
   ```bash
   python3 code/02_sql_queries.py
   ```
   *Runs the core tutorial SQL queries (`INNER JOIN`, composite `SELF-JOIN`, `GROUP BY`, and `HAVING COUNT >= 3`), validating 3,755 matched parent-child pairs.*

3. **Estimate Econometric Models and Produce Figures/Tables**:
   ```bash
   python3 code/03_ige_analysis.py
   ```
   *Estimates OLS specifications with father-clustered standard errors (Models 1–5), tests life-cycle stratification and household-role sensitivity, and writes publication-ready figures to `results/figures/` and tables to `results/tables/`.*

4. **Compile the Blog Post Publication**:
   ```bash
   quarto render BlogPost6.qmd --to html
   quarto render BlogPost6.qmd --to pdf
   ```

---

## 4. Key Findings Summary

| Specification | Econometric Rationale | Estimated IGE ($\beta$) | Father-Clustered SE | $R^2$ | Sample Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Single-Year Snapshot (1979 / 2016)** | Transitory shocks induce classical errors-in-variables | **0.303** | (0.034) | 0.058 | 3,755 |
| **2. Multi-Year Father (1979–83, Child 2016)** | Averaging father's family income reduces transitory volatility | **0.500** | (0.029) | 0.112 | 3,755 |
| **3. Both Multi-Year Permanent Income** | Proxy for persistent long-run family economic status | **0.467** | (0.025) | 0.129 | 3,755 |
| **4. Young Offspring (Age < 35)** | Early-career wage suppression (Haider-Solon bias) | **0.429** | (0.038) | 0.093 | 1,573 |
| **5. Prime-Age Offspring (Age 35–55)** | Mature career earnings closer to permanent economic status | **0.537** | (0.039) | 0.119 | 2,182 |

### Key Takeaways
1. **SQL as an Applied Econometric Tool**: Longitudinal family matching is fundamentally a relational database operation. Self-joins on composite 1968 identifiers bridge generational divides with zero manual bookkeeping.
2. **Evidence Consistent with Attenuation Bias**: Measuring parental income in a single year yields an estimated elasticity of 0.303 compared to 0.500 under multi-year averaging, a magnitude and direction closely aligning with classical errors-in-variables predictions.
3. **Age-Cohort Differences and Life-Cycle Timing**: Measuring offspring before age 35 yields substantially lower persistence estimates ($\beta = 0.429$) relative to observation in prime working years ($\beta = 0.537$), with a statistically significant difference ($\Delta\beta = 0.108, p = 0.038$). While cross-sectional age comparisons reflect both cohort and age dynamics, this upward progression aligns with theoretical predictions of life-cycle attenuation (Haider & Solon, 2006; Grawe, 2006; Nybom & Stuhler, 2016), as illustrated in our stylized simulation.
