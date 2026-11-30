# Blog Post 10: Applied Machine Learning — Chicago Home Price Prediction & Valuation Equity (2023–2025)

Out-of-time empirical comparison of hedonic linear models and regularized tree ensembles for City of Chicago single-family residential sales (`2023–2025`), evaluating predictive accuracy (`Log-RMSE`, `Log-R2`, `MdAPE`, `Dollar MAE`), IAAO horizontal uniformity (`COD`) and vertical valuation equity (`PRD`, `PRB`), same-model Ridge ablation, unseen-parcel generalization, paired bootstrap confidence intervals, raw-feature out-of-sample permutation importance, and stratified Partial Dependence (PDP) diagnostics.

## Data Sources (Programmatic Anonymous Socrata API)

All records are queried directly from the [Cook County Open Data Portal](https://datacatalog.cookcountyil.gov/) (`datacatalog.cookcountyil.gov`) with anonymous HTTPS access (no App Token or account required) and strictly joined on zero-padded 14-digit `pin` and `year` (`validate="many_to_one"`, preventing cross-year look-ahead bias):

1. **Assessor - Parcel Sales** (`wvhk-k5uv`): Arm's-length residential property transactions (`2023–2025`), filtered to Chicago townships (`70–77`) and residential single-family property classes (`202–210, 234, 278, 295`), excluding multi-parcel transfers (`is_multisale=false`) and records flagged by CCAO's `sale_filter_less_than_10k`, `sale_filter_same_sale_within_365`, and `sale_filter_deed_type` indicators.
2. **Assessor - Single and Multi-Family Improvement Characteristics** (`x54s-btds`): Sale-year structural building characteristics (`card=1`, `pin_is_multicard=false`) joined by `pin` and `year`.
3. **Assessor - Parcel Universe** (`nj4t-kc8j`): Sale-year spatial coordinates (`lat`, `lon`), township/community area, elementary school district, walkability score, FEMA/First Street flood risk, and airport noise metrics joined strictly by `pin` and `year`.

Assessor-estimated market or tax valuation columns are strictly excluded to prevent target leakage.

## Directory Structure

```text
10/
├── code/
│   ├── pipeline_utils.py                     # Shared leak-free GroupMedianImputer, feature specs & IAAO metrics
│   ├── 01_fetch_and_clean.py                 # Anonymous Socrata API ingestion, strict (pin, year) join & features
│   ├── 02_train_and_eval.py                  # Temporal split (2023–24 train / 2025 test), CV tuning, ablation & bootstrap
│   └── 03_interpret_and_plot.py              # Raw-feature OOS permutation importance, stratified PDP & 3 PNG figures
├── data/
│   ├── raw/
│   │   ├── ccao_sales_chicago_2023_2025.csv      # Raw Socrata Parcel Sales snapshot (31,218 rows)
│   │   ├── ccao_chars_chicago_2023_2025.csv      # Matched sale-year improvement characteristics (29,456 rows)
│   │   └── ccao_universe_chicago_2023_2025.csv   # Matched sale-year Parcel Universe records (29,881 rows)
│   └── processed/
│       ├── chicago_sf_sales_2023_2025.csv        # Final cleaned modeling dataset (30,614 rows)
│       ├── cv_grid_results.csv                   # Full 5-fold CV hyperparameter search log
│       ├── fitted_models.joblib                  # Fitted end-to-end scikit-learn pipelines & OOF Duan factors
│       ├── oos_predictions_2025.csv              # 2025 single-pass OOS predictions and sales ratios (10,139 rows)
│       ├── oos_decile_equity_2025.csv            # 2025 actual sale-price decile calibration & equity summary
│       ├── bootstrap_hgb_vs_ridge_2025.csv       # 1,000-draw paired bootstrap 95% CIs (HistGBR vs. Ridge)
│       ├── permutation_importance_2025.csv       # Raw-feature OOS permutation importance (HistGBR vs. Ridge)
│       └── pdp_interaction_2025.csv              # Stratified house_age PDP curves (North/Lakefront vs. South/West)
├── results/
│   ├── figures/
│   │   ├── fig1_chicago_spatial_and_distribution.png  # Spatial price map & train/test log-price distributions
│   │   ├── fig2_oos_accuracy_and_equity.png           # 2025 OOS calibration & decile vertical equity ratios
│   │   └── fig3_interpretability_pdp_and_importance.png # OOS permutation importance & stratified house-age PDP
│   └── tables/
│       ├── table1_sample_summary.csv                  # 2023–2024 train vs. 2025 test sample summary
│       ├── table2_cv_tuning.csv                       # 5-fold CV tuning ranges, selected params & tuning times
│       ├── table3_oos_performance_and_equity.csv      # 2025 OOS accuracy & IAAO COD / PRD / PRB metrics
│       ├── table4_ablation_ridge.csv                  # Same-model 3-step Ridge ablation (Core -> Structural -> Full)
│       └── table5_unseen_pins_2025.csv                # 2025 strictly unseen-PIN subgroup evaluation (8,904 sales / 8,476 PINs)
├── BlogPost10.qmd                                 # Primary Quarto manuscript (echo: false, narrative prose)
├── BlogPost10.html                                # Rendered self-contained HTML deliverable
├── BlogPost10.pdf                                 # Rendered publication PDF deliverable
└── README.md                                      # Project documentation & replication guide
```

## Replication Instructions & Estimated Runtime

Run commands from inside the `10/` directory (`cd 10`).

### 1. Python Dependencies

Tested environment: **Python 3.14.10** (`scikit-learn >= 1.7` is required for `partial_dependence(..., custom_values=...)` in `03_interpret_and_plot.py`).

Pinned package versions (`requirements.txt` equivalent):

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.2
requests==2.34.2
joblib==1.6.0
tabulate==0.10.0
ipykernel==7.4.0
```

Install exact versions (add `jupyter` if rendering via Quarto in a fresh Python environment without system Jupyter):

```bash
pip install numpy==2.5.5 pandas==2.3.3 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 requests==2.34.2 joblib==1.6.0 tabulate==0.10.0 ipykernel==7.4.0 jupyter
```

### 2. Run the End-to-End Pipeline

`01_fetch_and_clean.py` reuses cached snapshots in `data/raw/` by default (~3 seconds; pass `--refresh-api` to re-download live data across 2023–2025, which takes ~3–4 minutes depending on API latency):

```bash
python3 code/01_fetch_and_clean.py
python3 code/02_train_and_eval.py
python3 code/03_interpret_and_plot.py
```

**Estimated total runtime (~11–12 minutes from cached raw CSVs):**
- `code/01_fetch_and_clean.py`: ~3s from `data/raw/` cache (~4 min with `--refresh-api`)
- `code/02_train_and_eval.py`: ~11 min (5-fold CV tuning across 18 Random Forest configs [~356s], 30 HistGradientBoosting configs [~292s], Ridge ablation, unseen-PIN evaluation, and 1,000-draw paired bootstrap)
- `code/03_interpret_and_plot.py`: ~45s (15-repeat raw-feature OOS permutation importance on 10,139 rows + stratified PDPs + 300 DPI plotting)

### 3. Render HTML and PDF Deliverables

Requires Quarto (`>= 1.4`) and a LaTeX engine (`pdflatex` / `xelatex` / `lualatex`); run with internet access when rendering HTML so Pandoc embeds Google Fonts (`Source Sans Pro`) into the self-contained deliverable:

```bash
quarto render BlogPost10.qmd --to html
quarto render BlogPost10.qmd --to pdf
```

*(Note: on Linux/RStudio systems where `quarto` is not on `PATH`, substitute RStudio's bundled binary `/usr/lib/rstudio/resources/app/bin/quarto/bin/quarto`.)*
