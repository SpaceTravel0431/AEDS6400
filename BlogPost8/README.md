# Blog Post 8: Demystifying Statistical Inference

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: October 27, 2026  
**Primary Question**: *How do bootstrap resampling, confidence interval coverage, and hypothesis tests work dynamically under repeated simulation, and why do static formulas so frequently lead to misinterpretation?*  
**Methodological Key**: Class 15 Monte Carlo simulation, Nonparametric Bootstrap, Coverage probability auditing, and Null-distribution simulation in Python (`numpy`, `pandas`, `scipy`, `matplotlib`, `plotly`).

---

## 1. Project Overview & Findings

This project implements a complete, simulation-based computational workflow to deconstruct and demystify the three foundational pillars of frequentist statistical inference:
1. **The Nonparametric Bootstrap (Rubric Pt. 7)**:
   - Treats a single empirical sample ($n = 100$) drawn from a right-skewed lognormal salary distribution ($\mu_0 = \$50.0\text{k}, \sigma = \$15.0\text{k}$) as an empirical population $\hat{F}_n$.
   - Draws $B = 2,000$ bootstrap resamples with replacement to approximate the sampling distribution of the mean, constructing a 95% Percentile Confidence Interval of $[\$47.68\text{k}, \$54.23\text{k}]$.
2. **Empirical Verification of 95% Coverage (Rubric Pt. 8)**:
   - Simulates $M = 1,000$ independent parallel universes from the known ground-truth DGP, computing a 95% bootstrap confidence interval for each realization.
   - Demonstrates that the procedure achieves an empirical coverage rate of **94.50%**, consistent with the frequentist nominal 95% coverage target over repeated draws.
   - Provides an interactive Plotly caterpillar plot tracking the first 100 realized intervals.
3. **Null Distribution Simulation, Rejection Regions, and p-values (Rubric Pt. 9 & 10)**:
   - Evaluates a public policy claim ($H_0: \mu = \$48.0\text{k}$) by simulating $B_{\text{null}} = 10,000$ independent samples strictly under the null hypothesis.
   - Empirically identifies the two-sided 5% rejection thresholds of [$45.18\text{k}, \$50.82\text{k}]$ using the 95th percentile of absolute deviations from the null mean.
   - Projects the observed sample statistic ($\bar{Y}_{\text{obs}} = \$50.86\text{k}$) onto the null distribution, computing an empirical $p$-value of **0.0478**, illustrating that $p$-values measure data compatibility under $H_0$ rather than the posterior probability of the hypothesis itself.

---

## 2. Directory Structure

```text
8/
├── data/
│   ├── raw/
│   │   └── observed_salaries.csv             # The single empirical sample (n=100) drawn from the DGP
│   └── processed/
│       ├── single_sample_bootstrap_means.csv # B=2,000 bootstrap mean replications
│       ├── coverage_simulation_all_1000.csv  # M=1,000 Monte Carlo sample estimates & CI bounds
│       ├── caterpillar_sample100.csv         # First 100 intervals for baseline visualization
│       ├── interactive_caterpillar_multiview.csv # Multi-view CI coverage data for varying n and conf levels
│       ├── null_distribution_10000.csv       # 10,000 sample means simulated under H0: mu=48.0k
│       └── simulation_parameters_summary.csv # Master parameter audit log
├── code/
│   ├── 01_simulate_data.py                   # Data generation, bootstrap, coverage & null simulation
│   └── 02_build_figures.py                    # Generates static PNG figures and interactive Plotly HTML
├── results/
│   ├── figures/
│   │   ├── fig1_population_vs_sample.png     # PDF of true population vs. observed sample
│   │   ├── fig2_bootstrap_distribution.png   # Bootstrap sampling distribution with 95% CI bounds
│   │   ├── fig3_caterpillar_static.png       # Static fallback for the 100-interval coverage plot
│   │   ├── view_caterpillar_interactive.html # Interactive Plotly widget with hover tooltips
│   │   └── fig4_null_hypothesis_distribution.png # Null sampling distribution, rejection zones & p-value
│   └── tables/
│       ├── table1_descriptive_stats.csv      # Population vs. sample summary statistics
│       └── table2_inference_summary.csv      # Inferential benchmarks and empirical results
├── BlogPost8.qmd                             # Primary Quarto publication manuscript (non-sectioned)
├── BlogPost8.html                            # Compiled self-contained HTML publication
├── BlogPost8.pdf                             # Compiled publication PDF (1-inch margins, wrapped tables)
└── README.md                                 # Replication guide and documentation
```

---

## 3. Replication Protocol

*(All replication commands are intended to be executed from the repository root containing the `8/` directory).*

### Step 1: Environment & Dependencies
Ensure Python 3 (>= 3.10) and Quarto CLI are available. Required packages:
```bash
pip install numpy pandas scipy matplotlib plotly jupyter ipykernel
```

### Step 2: Reproduce Data & Figures
Run the automated pipeline scripts in sequence:
```bash
# 1. Run all simulations and generate raw/processed data:
python3 8/code/01_simulate_data.py

# 2. Build publication figures and interactive HTML widgets:
python3 8/code/02_build_figures.py
```

### Step 3: Render Publication Document
Render the self-contained Quarto HTML and publication-ready PDF:
```bash
# Render self-contained HTML publication:
quarto render 8/BlogPost8.qmd --to html

# Render publication PDF:
quarto render 8/BlogPost8.qmd --to pdf
```
*(Note: If `quarto` is installed in a non-standard location such as RStudio's embedded binary directory, ensure it is added to your `$PATH` or call `/usr/lib/rstudio/resources/app/bin/quarto/bin/quarto` directly).*
The compiled outputs will be written to `8/BlogPost8.html` and `8/BlogPost8.pdf`.
