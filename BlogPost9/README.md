# Blog Post 9: Predicting Stock Returns with Gradient Boosting

Independent extension of our Class 1 stock-picking experiment through Class 21's Python **gradient boosting** framework, across a unified **105-stock large-cap universe** (`Original 95 + V, MA, BRK-B, PGR, SYK, ADP, MRSH [formerly MMC], NOC, TRV, UBER`, plus `SPY`), with a `2026-11-01` data cutoff.

## Directory Structure

```text
./
├── data/
│   ├── raw/
│   │   ├── Full_Results.xlsx                          # Fall 2026 N=45 classroom teams dataset
│   │   ├── prices_2022_20261101.csv                   # Cached 105-stock daily OHLCV/adjusted prices (< 2026-11-01)
│   │   ├── spy_2022_20261101.csv                      # Cached SPY daily benchmark prices (< 2026-11-01)
│   │   └── class1_top10_gspc_2010_20260901.csv        # 2010–2026-09-01 monthly cache for Class 1 PDF diagnostic
│   └── processed/
│       ├── baseline_top10_asof_20260831.csv           # Native R XGBoost Top-10 picks & w_xgb weights (as of 2026-08-31)
│       ├── baseline_all105_ranking_asof_20260831.csv  # Full 105-stock R XGBoost ranking (as of 2026-08-31)
│       ├── baseline_oos_20day_backtest.csv            # Native R OOS backtest strictly <= 2026-08-31 (33 periods)
│       ├── class1_r_oos_backtest.csv                  # Native R full 35-period OOS backtest (through 2026-10-16)
│       ├── class1_adjusted_p2_holdings_sep_oct_2026.csv # Portfolio 2 holdings + PDF L-BFGS-B diagnostic table
│       ├── portfolio1_subjective_holdings_asof_20260831.csv # Illustrative Intuition-Based Portfolio weights
│       ├── portfolio1_subjective_realized_2m.csv      # Portfolio 1 Sep–Oct 2026 stock-level realized returns
│       ├── portfolio2_xgboost_realized_2m.csv         # Portfolio 2 Sep–Oct 2026 stock-level realized returns
│       ├── portfolio1_vs_portfolio2_vs_spy_2m_daily.csv   # R daily Sep–Oct 2026 wealth paths
│       ├── portfolio1_vs_portfolio2_vs_spy_2m_summary.csv # R Sep–Oct 2026 two-portfolio vs. SPY summary
│       ├── classroom_45teams_summary.csv              # Paired t-test, Wilcoxon & bootstrap summary (N=45 teams)
│       ├── classroom_45teams_bootstrap.csv            # 10,000 paired bootstrap mean differences
│       ├── two_portfolios_daily_sep_nov_2026.csv      # Python daily Sep–Oct 2026 curves for Figure 1B
│       ├── validation_tuning_curves.csv               # Purged 2023 H2 validation RMSE & Rank IC curves
│       ├── oos_monthly_returns_2024_2026.csv          # 35-period OOS gross/net returns, turnover, IC & wealth
│       └── feature_importances.csv                    # Mean OOS split importances (Improved GBR vs. Random Forest)
├── code/
│   ├── UPenn_XGBoostStockPrediction_adjusted.R        # Class 1 R baseline (adjusted from classroom script & handout; not included)
│   ├── 01_acquire_stock_data_api.py                   # Yahoo Finance v8 API / cache loader, N=45 stats & Sep–Oct evaluation
│   ├── 02_gradient_boosting_models.py                 # Purged 2023 H2 tuning & 35-period OOS modeling (Tables 2–4)
│   └── 03_build_figures.py                            # Generates the 4 main manuscript figures (fig1–fig4)
├── results/
│   ├── figures/
│   │   ├── fig1_classroom_experiment.png              # Classroom N=45 distribution & Sep–Oct two-portfolio curves
│   │   ├── fig2_hyperparameter_and_importance.png     # 2023 H2 validation curves & mean OOS feature importances
│   │   ├── fig3_cumulative_returns_and_drawdown.png   # 35-period OOS net wealth ($100k start) & underwater drawdowns
│   │   ├── fig4_capm_and_rank_ic.png                  # Period-by-period Rank IC & CAPM net excess return scatter
│   │   ├── baseline_oos_20day_backtest.png            # R pre-cutoff 33-period cumulative gross return chart
│   │   ├── class1_r_oos_backtest.png                  # R full 35-period cumulative gross return chart (+88.39% vs +66.77%)
│   │   ├── class1_top10_corr.png                      # Top-10 historical monthly correlation matrix (R diagnostic)
│   │   └── portfolio1_vs_portfolio2_vs_spy_2m.png     # R Sep–Oct 2026 two-portfolio vs. SPY daily comparison
│   └── tables/
│       ├── table1_classroom_and_twoportfolio.csv      # Table 1: Sep–Oct simulation & N=45 classroom experiment
│       ├── table1b_twoportfolio_holdings.csv          # Stock-level Sep–Oct holdings breakdown for Portfolios 1 & 2
│       ├── table2_validation_hyperparameters.csv      # Table 2: Purged 2023 H2 hyperparameter tuning summary
│       ├── table3_statistical_performance.csv         # Table 3: OOS mean period RMSE/MSE, Rank IC & hit rates
│       └── table4_economic_performance.csv            # Table 4: OOS gross/net CAGR, Sharpe, alpha, drawdown & turnover
├── BlogPost9.qmd                                      # Primary Quarto manuscript
├── BlogPost9.html                                     # Rendered self-contained HTML deliverable
├── BlogPost9.pdf                                      # Rendered 5-page publication PDF deliverable
└── README.md                                          # Repository documentation and replication guide
```

> **Note on R vs. Python Benchmarks:** `Class 1 Adjusted (R Design)` in Tables 3–4 (`02_gradient_boosting_models.py`) is a Class 1-inspired `sklearn` Python baseline approximating the corrected classroom XGBoost design under a unified Python/10 bps net-cost pipeline. The native R `xgboost` 35-period gross backtest is generated separately by `code/UPenn_XGBoostStockPrediction_adjusted.R` and saved in `data/processed/class1_r_oos_backtest.csv` (`+88.39%` vs. `+66.77%` for `SPY`). References to `UPenn_XGBoostStockPrediction.r` and `R_Crash_Course_Assignment.pdf` denote the original course materials (not included in this repository).

## Replication Instructions

Run commands from the project root directory (containing `BlogPost9.qmd` and `code/`); all R and Python scripts use strictly relative paths and also support running from inside `code/`.

### 1. Class 1 R Replication (`code/UPenn_XGBoostStockPrediction_adjusted.R`)

Reuses cached CSVs in `data/raw/` if present (or automatically downloads and caches them via `tidyquant::tq_get()` if missing), generates the `2026-09-01` Portfolio 2 holdings (`data/processed/class1_adjusted_p2_holdings_sep_oct_2026.csv`), and writes the native R OOS backtest (`data/processed/class1_r_oos_backtest.csv`):

```bash
Rscript code/UPenn_XGBoostStockPrediction_adjusted.R
```

*Requires R packages: `tidyquant`, `tidyverse`, `tidymodels`, `slider`, `xgboost`.*

### 2. Blog Post 9 Python & Quarto Replication

Install Python dependencies (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `openpyxl`, `requests`) and run the three scripts sequentially (`01_acquire_stock_data_api.py` reuses cached `data/raw/` CSVs by default; pass `--refresh-api` to force re-downloading from Yahoo Finance):

```bash
python3 code/01_acquire_stock_data_api.py
python3 code/02_gradient_boosting_models.py
python3 code/03_build_figures.py
```

Render the Quarto deliverables (requires Quarto, `jupyter` and `tabulate` for Python execution/table formatting, plus a TeX distribution such as TeX Live or TinyTeX):

```bash
quarto render BlogPost9.qmd --to html
quarto render BlogPost9.qmd --to pdf
```
