# UPenn_XGBoostStockPrediction_minimal_correction_2026-08-31.R
# Blog Post 9 - Corrected Classroom XGBoost Baseline (NOT the improved model)
# This version keeps all 105 candidate tickers from adjusted.R UNCHANGED.
# It preserves the six-signal XGBoost design, the pre-2024 training split,
# original XGBoost hyperparameters, Top-10 selection and positive-prediction weighting.
# Only correctness / reproducibility adjustments are made:
#   - True trailing 5-trading-day feature (not four).
#   - No pre/post-2024 training-target leakage or post-2026-08-31 decision information.
#   - Current recommendation uses an UNLABELED 2026-09-01 inference row,
#     computed exclusively from prices observed through 2026-08-31.
#   - All 20-day realized stock returns and SPY benchmarks end on the SAME dates.
#   - Correct frequency for annualization; Top-10 weights normalized within Top-10.
#   - Keep the original XGBoost baseline intact. Add a clearly labeled
#     illustrative subjective Portfolio 1 and a SEPARATE post-selection
#     two-month realized evaluation; neither affects Model 1 training/selection.
# No future returns are used in the formation of the 2026-08-31 recommendation.
# The added Sep-Oct 2026 evaluation is strictly out-of-sample and occurs AFTER
# both portfolios are specified; it does not change any XGBoost prediction.

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidyquant)
  library(tidymodels)
  library(slider)
  library(xgboost)
})
set.seed(123)

# ---- Date convention ---------------------------------------------------------
# Information available at the close of 2026-08-31 is the selection cutoff.
# The next trading session is 2026-09-01. Predictions for that session use only
# indicators ending on 2026-08-31. No 2026-09-01 prices are read for ranking.
as_of_date <- as.Date("2026-08-31")
prediction_date <- as.Date("2026-09-01")
train_cut <- as.Date("2024-01-01")
horizon <- 20L
periods_per_year <- 252 / horizon
rf_annual_assumed <- 0.04  # illustrative fixed assumption, NOT a historical yield series
rf_per_period <- (1 + rf_annual_assumed)^(1 / periods_per_year) - 1

# ---- Project paths / reproducible input -------------------------------------
resolve_project_root <- function() {
  if (dir.exists("data") || file.exists("BlogPost9.qmd")) return(".")
  if (dir.exists("../data") || file.exists("../BlogPost9.qmd")) return("..")
  stop("Run from project root or its code/ folder.")
}
project_root <- resolve_project_root()
raw_dir <- file.path(project_root, "data", "raw")
proc_dir <- file.path(project_root, "data", "processed")
fig_dir <- file.path(project_root, "results", "figures")
dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(proc_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

# ---- Exact unchanged 105-stock universe -------------------------------------
tickers <- c(
  # Technology (20)
  "AAPL", "MSFT", "NVDA", "GOOG", "META", "AMZN", "AVGO", "ORCL", "ADBE", "CRM",
  "CSCO", "AMD", "INTC", "QCOM", "TXN", "IBM", "NOW", "INTU", "AMAT", "MU",
  # Financials (18)
  "JPM", "BAC", "WFC", "GS", "MS", "BLK", "C", "SCHW", "SPGI", "AXP",
  "USB", "PNC", "TFC", "COF", "V", "MA", "BRK-B", "PGR",
  # Healthcare (16)
  "UNH", "JNJ", "LLY", "PFE", "MRK", "ABBV", "TMO", "DHR", "ABT", "BMY",
  "AMGN", "GILD", "CVS", "ISRG", "MDT", "SYK",
  # Consumer Discretionary (11)
  "TSLA", "HD", "MCD", "NKE", "SBUX", "LOW", "TJX", "BKNG", "CMG", "ORLY", "UBER",
  # Consumer Staples (9)
  "WMT", "COST", "PG", "KO", "PEP", "PM", "MO", "CL", "EL",
  # Industrials (14)
  "CAT", "GE", "HON", "UPS", "BA", "RTX", "DE", "LMT", "MMM", "ETN",
  "ADP", "MRSH", "NOC", "TRV",
  # Energy (5)
  "XOM", "CVX", "COP", "SLB", "EOG",
  # Communication / Media (5)
  "NFLX", "DIS", "CMCSA", "TMUS", "VZ",
  # Real Estate / Utilities / Materials (7)
  "AMT", "PLD", "NEE", "DUK", "SO", "LIN", "APD"
)
stopifnot(length(tickers) == 105L, !anyDuplicated(tickers))

# Prefer cached CSVs under data/raw/ for offline reproducibility; if missing,
# download directly via tidyquant::tq_get() and cache for downstream Python scripts.
stock_file <- file.path(raw_dir, "prices_2022_20261101.csv")
spy_file   <- file.path(raw_dir, "spy_2022_20261101.csv")
if (!file.exists(stock_file)) {
  cat("Cache missing; downloading 105-stock history via tidyquant::tq_get()...\n")
  raw_dl <- tq_get(tickers, from = "2022-01-01", to = "2026-11-01") %>%
    mutate(date = as.Date(date)) %>%
    filter(date < as.Date("2026-11-01")) %>%
    arrange(symbol, date)
  readr::write_csv(raw_dl, stock_file)
}
if (!file.exists(spy_file)) {
  cat("Cache missing; downloading SPY history via tidyquant::tq_get()...\n")
  spy_dl <- tq_get("SPY", from = "2022-01-01", to = "2026-11-01") %>%
    mutate(date = as.Date(date)) %>%
    filter(date < as.Date("2026-11-01")) %>%
    arrange(date)
  readr::write_csv(spy_dl, spy_file)
}
prices <- readr::read_csv(stock_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(symbol %in% tickers, date <= as_of_date) %>%
  select(symbol, date, adjusted) %>%
  drop_na(symbol, date, adjusted) %>%
  arrange(symbol, date)

spy <- readr::read_csv(spy_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(date <= as_of_date) %>%
  select(date, spy_price = adjusted) %>%
  drop_na(date, spy_price) %>%
  arrange(date) %>%
  mutate(spy_ret = spy_price / lag(spy_price) - 1)

if (anyDuplicated(prices[c("symbol", "date")])) stop("Duplicate symbol/date in stock cache.")
if (anyDuplicated(spy$date)) stop("Duplicate dates in SPY cache.")
if (!as_of_date %in% spy$date) stop("SPY cache has no 2026-08-31 closing price.")
missing_tickers <- setdiff(tickers, unique(prices$symbol[prices$date == as_of_date]))
if (length(missing_tickers)) {
  stop("105-stock universe cannot be reproduced as of 2026-08-31; missing closing prices for: ",
       paste(missing_tickers, collapse = ", "))
}
if (min(prices$date) > as.Date("2022-06-01")) stop("Insufficient historical stock data.")

# ---- Six original-classroom-style causal features ---------------------------
# Append a synthetic UNLABELED trading day for inference only. Its features
# use lagged returns and prices, so NO future prices or future labels are needed.
prices_extended <- bind_rows(
  prices,
  tibble(symbol = tickers, date = prediction_date, adjusted = NA_real_)
) %>% arrange(symbol, date)
spy_extended <- bind_rows(
  spy,
  tibble(date = prediction_date, spy_price = NA_real_, spy_ret = NA_real_)
) %>% arrange(date)

feature_cols <- c("mom_1m", "mom_3m", "mom_6m", "vol_1m", "ret_5d", "excess_ret")
features <- prices_extended %>%
  group_by(symbol) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(daily_return = adjusted / lag(adjusted) - 1) %>%
  ungroup() %>%
  left_join(spy_extended %>% select(date, spy_ret), by = "date") %>%
  group_by(symbol) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    mom_1m = lag(adjusted, 1) / lag(adjusted, 21) - 1,
    mom_3m = lag(adjusted, 1) / lag(adjusted, 63) - 1,
    mom_6m = lag(adjusted, 1) / lag(adjusted, 126) - 1,
    vol_1m = slider::slide_dbl(lag(daily_return), sd,
                               .before = 20, .complete = TRUE),
    # Five completed daily returns: t-6 close to t-1 close.
    ret_5d = lag(adjusted, 1) / lag(adjusted, 6) - 1,
    excess_ret = lag(daily_return - spy_ret, 1)
  ) %>%
  ungroup() %>%
  drop_na(all_of(feature_cols))

# ---- Consistent 20-SPY-trading-day future labels ----------------------------
# Using the SPY calendar avoids mismatched end dates when an individual stock
# has a missing observation. All missing realized prices are omitted from labels.
spy_target <- spy %>%
  mutate(target_date = lead(date, horizon),
         spy_return_20d = lead(spy_price, horizon) / spy_price - 1) %>%
  select(date, target_date, spy_return_20d)

prices_at_target <- prices %>%
  transmute(symbol, target_date = date, price_at_target = adjusted)

labeled <- features %>%
  filter(date <= as_of_date) %>%
  left_join(spy_target, by = "date") %>%
  left_join(prices_at_target, by = c("symbol", "target_date")) %>%
  mutate(target = price_at_target / adjusted - 1) %>%
  drop_na(target, target_date, spy_return_20d) %>%
  select(symbol, date, target_date, target, spy_return_20d, all_of(feature_cols))

# Strict separation: no training row has a target endpoint in the test period.
train <- labeled %>% filter(date < train_cut, target_date < train_cut)
test  <- labeled %>% filter(date >= train_cut)
if (nrow(train) == 0 || nrow(test) == 0) stop("Insufficient train/test observations.")
stopifnot(all(train$target_date < train_cut),
          all(test$date >= train_cut),
          all(test$target_date <= as_of_date))
cat(sprintf("Train: %d observations (max target end: %s)\n",
            nrow(train), as.character(max(train$target_date))))
cat(sprintf("Test:  %d observations (max target end: %s)\n",
            nrow(test), as.character(max(test$target_date))))

# ---- Original XGBoost algorithm / original hyperparameters -------------------
rec <- recipes::recipe(
  target ~ mom_1m + mom_3m + mom_6m + vol_1m + ret_5d + excess_ret,
  data = train
)
xgb_spec <- parsnip::boost_tree(
  trees = 300, tree_depth = 5, learn_rate = 0.05,
  loss_reduction = 0, min_n = 10
) %>%
  parsnip::set_engine("xgboost", nthread = 1) %>%
  parsnip::set_mode("regression")
final_fit <- workflows::workflow() %>%
  workflows::add_recipe(rec) %>%
  workflows::add_model(xgb_spec) %>%
  parsnip::fit(data = train)

# ---- Out-of-sample predictions ----------------------------------------------
preds <- bind_cols(test, predict(final_fit, test))
rmse <- sqrt(mean((preds$target - preds$.pred)^2))
rank_ic_by_date <- preds %>%
  group_by(date) %>%
  summarise(
    rank_ic = if (n() >= 3 && sd(.pred) > 0 && sd(target) > 0)
      cor(.pred, target, method = "spearman") else NA_real_,
    .groups = "drop"
  )
mean_rank_ic <- mean(rank_ic_by_date$rank_ic, na.rm = TRUE)

# ---- Original Top-10 selection and positive-prediction weights ---------------
positive_weights <- function(x) {
  p <- pmax(as.numeric(x), 0)
  if (sum(p) == 0) return(rep(1 / length(p), length(p)))
  p / sum(p)
}

# 2026-09-01 is the prediction-session row, but all six features on that row
# strictly depend on <= 2026-08-31 data (there is no Sep-01 price or label).
current_features <- features %>%
  filter(date == prediction_date) %>%
  select(symbol, date, all_of(feature_cols))
if (nrow(current_features) != length(tickers)) {
  stop("Missing one or more of the 105 stocks in the synthetic as-of-date prediction row.")
}
current_pred <- bind_cols(current_features,
                          predict(final_fit, current_features)) %>%
  arrange(desc(.pred), symbol) %>%
  mutate(Rank = row_number())

portfolio <- current_pred %>%
  slice_head(n = 10) %>%
  mutate(weight = positive_weights(.pred),
         allocation_usd = 100000 * weight) %>%
  select(Rank, symbol, predicted_20d_return = .pred, weight, allocation_usd)
stopifnot(nrow(portfolio) == 10L, abs(sum(portfolio$weight) - 1) < 1e-10)
expected_portfolio_20d_return <- sum(portfolio$weight * portfolio$predicted_20d_return)

cat("\n=== CORRECTED ORIGINAL XGBOOST: 2026-08-31 INFORMATION CUTOFF ===\n")
cat("Prediction session:", as.character(prediction_date), "\n")
cat("The entire selection uses information through 2026-08-31 only.\n")
print(portfolio, n = Inf)
cat(sprintf("Model-implied portfolio 20-day expected return: %.2f%%\n",
            100 * expected_portfolio_20d_return))
cat(sprintf("Portfolio weights total: %.2f%%\n", 100 * sum(portfolio$weight)))

# For the complete ranking, nonselected stocks receive ZERO portfolio weight.
full_ranking <- current_pred %>%
  left_join(portfolio %>% select(symbol, weight), by = "symbol") %>%
  mutate(weight = replace_na(weight, 0)) %>%
  select(Rank, Ticker = symbol, predicted_20d_return = .pred, weight)

readr::write_csv(portfolio, file.path(proc_dir, "baseline_top10_asof_20260831.csv"))
readr::write_csv(full_ranking, file.path(proc_dir, "baseline_all105_ranking_asof_20260831.csv"))

# ---- Like-for-like 20-trading-day OOS backtest -------------------------------
# Rebalance every 20 SPY trading days; take the top 10 as of each starting date.
# The stock return and SPY return both run from t close to t+20 close.
eligible_dates <- spy_target %>%
  filter(date >= train_cut, !is.na(target_date), target_date <= as_of_date) %>%
  arrange(date) %>% pull(date)
rebal_dates <- eligible_dates[seq.int(1L, length(eligible_dates), by = horizon)]
backtest <- preds %>%
  filter(date %in% rebal_dates) %>%
  group_by(date) %>%
  arrange(desc(.pred), symbol, .by_group = TRUE) %>%
  slice_head(n = 10) %>%
  mutate(weight = positive_weights(.pred)) %>%
  ungroup()

check_n <- backtest %>% count(date)
if (nrow(check_n) != length(rebal_dates) || any(check_n$n != 10)) {
  stop("One or more rebalance dates have fewer than 10 labeled stocks.")
}
returns <- backtest %>%
  group_by(date, target_date) %>%
  summarise(portfolio_return = sum(weight * target), .groups = "drop") %>%
  left_join(spy_target %>% select(date, spy_return = spy_return_20d), by = "date") %>%
  arrange(date)
if (nrow(returns) != length(rebal_dates) || anyNA(returns$spy_return)) {
  stop("Backtest stock/SPY dates could not be aligned reliably.")
}
returns <- returns %>%
  mutate(cumulative_portfolio = cumprod(1 + portfolio_return),
         cumulative_spy = cumprod(1 + spy_return))

# Metrics use the actual 20-day return frequency, not daily annualization.
if (nrow(returns) < 3 || sd(returns$portfolio_return) == 0) {
  stop("Too few backtest observations for Sharpe/CAPM calculations.")
}
excess_portfolio <- returns$portfolio_return - rf_per_period
excess_market <- returns$spy_return - rf_per_period
annual_sharpe <- mean(excess_portfolio) / sd(excess_portfolio) *
  sqrt(periods_per_year)
capm <- lm(excess_portfolio ~ excess_market)
annual_jensen_alpha_approx <- unname(coef(capm)[1]) * periods_per_year
beta <- unname(coef(capm)[2])

cat("\n=== OUT-OF-SAMPLE DIAGNOSTICS (PRE-CUTOFF ONLY) ===\n")
cat(sprintf("OOS RMSE:                 %.5f\n", rmse))
cat(sprintf("Mean cross-sectional IC:  %.4f\n", mean_rank_ic))
cat(sprintf("Rebalance periods:        %d (non-overlapping 20 trading days)\n", nrow(returns)))
cat(sprintf("Portfolio cumulative:     %.2f%%\n", 100 * (tail(returns$cumulative_portfolio, 1) - 1)))
cat(sprintf("SPY cumulative:           %.2f%%\n", 100 * (tail(returns$cumulative_spy, 1) - 1)))
cat(sprintf("Annualized Sharpe:        %.3f (assumed rf=%.2f%% annual)\n",
            annual_sharpe, 100 * rf_annual_assumed))
cat(sprintf("Annualized Jensen alpha:  %.2f%% (linearized)\n",
            100 * annual_jensen_alpha_approx))
cat(sprintf("CAPM beta:                %.3f\n", beta))

readr::write_csv(returns, file.path(proc_dir, "baseline_oos_20day_backtest.csv"))

plot_oos <- ggplot(returns, aes(target_date)) +
  geom_line(aes(y = cumulative_portfolio, color = "Original XGBoost (corrected)"),
            linewidth = 1.1) +
  geom_line(aes(y = cumulative_spy, color = "S&P 500 (SPY)"),
            linewidth = 1.1) +
  labs(title = "Corrected Classroom XGBoost vs. S&P 500",
       subtitle = "Out-of-sample, non-overlapping 20-trading-day holds; information cutoff: 2026-08-31",
       x = "End of investment interval", y = "Growth of $1", color = "") +
  theme_minimal()
ggsave(file.path(fig_dir, "baseline_oos_20day_backtest.png"),
       plot_oos, width = 9, height = 5, dpi = 200)
cat("\nSaved ranking/holdings/backtest CSV files and cumulative-return chart.\n")


# ============================================================================
# 19. CLASSROOM PORTFOLIO 1: SUBJECTIVE PICKS (ILLUSTRATIVE, USER-EDITABLE)
# ============================================================================
# Portfolio 1 is selected independently of XGBoost. The example below reproduces
# the ten intuitive tickers in the uploaded adjusted.R and gives each 10%.
# IMPORTANT: These are example subjective choices, NOT documented historical
# choices by the student/team. Replace this list (and optionally the weights)
# with the team's genuine pre-2026-09-01 subjective picks if available.
# Both portfolios are fixed WITHOUT looking at September-October returns.
starting_capital <- 100000
subjective_tickers <- c(
  "AAPL", "MSFT", "NVDA", "AMZN", "GOOG",
  "META", "TSLA", "JPM", "LLY", "WMT"
)
subjective_weights <- rep(1 / length(subjective_tickers), length(subjective_tickers))

stopifnot(length(subjective_tickers) >= 5L,
          !anyDuplicated(subjective_tickers),
          all(subjective_tickers %in% tickers),
          length(subjective_tickers) == length(subjective_weights),
          all(is.finite(subjective_weights)),
          all(subjective_weights >= 0),
          abs(sum(subjective_weights) - 1) < 1e-10)

portfolio1 <- tibble(
  symbol = subjective_tickers,
  weight = subjective_weights,
  allocation_usd = starting_capital * subjective_weights
)
portfolio2 <- portfolio %>%
  transmute(symbol, weight, allocation_usd = starting_capital * weight)
stopifnot(abs(sum(portfolio2$weight) - 1) < 1e-10,
          abs(sum(portfolio2$allocation_usd) - starting_capital) < 1e-6)

cat("\n=== PORTFOLIO 1: ILLUSTRATIVE SUBJECTIVE PICKS, NOT MODEL-SELECTED ===\n")
print(portfolio1, n = Inf)
cat("\n=== PORTFOLIO 2: ORIGINAL XGBOOST TOP 10 (2026-08-31 INFORMATION) ===\n")
print(portfolio2, n = Inf)
readr::write_csv(portfolio1, file.path(proc_dir, "portfolio1_subjective_holdings_asof_20260831.csv"))

# ============================================================================
# 20. SEPARATE TWO-MONTH REALIZED EVALUATION (NO LOOK-AHEAD IN SELECTION)
# ============================================================================
# Only now (AFTER weights and picks are locked) load post-cutoff prices.
# The evaluation interval is 2026-09-01 CLOSE to 2026-10-30 CLOSE.
# Assume fully invested, fractional shares, buy-and-hold, zero trading costs.
# This roughly two-month evaluation is intentionally NOT the model's 20-day
# prediction horizon. Do not label realized two-month returns as 20-day forecasts.
formation_date <- as.Date("2026-09-01")
evaluation_end_date <- as.Date("2026-10-30")
eval_symbols <- union(portfolio1$symbol, portfolio2$symbol)

# These evaluation variables are never passed to final_fit or current_pred.
evaluation_stock_prices <- readr::read_csv(stock_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(symbol %in% eval_symbols,
         date >= formation_date, date <= evaluation_end_date) %>%
  select(symbol, date, adjusted) %>%
  arrange(symbol, date)
evaluation_spy_prices <- readr::read_csv(spy_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(date >= formation_date, date <= evaluation_end_date) %>%
  select(date, spy_price = adjusted) %>%
  arrange(date)

if (anyDuplicated(evaluation_stock_prices[c("symbol", "date")]) ||
    anyDuplicated(evaluation_spy_prices$date)) {
  stop("Duplicate symbol/date in evaluation data; cannot compare portfolios reliably.")
}
if (!all(c(formation_date, evaluation_end_date) %in% evaluation_spy_prices$date)) {
  stop("SPY evaluation data must include 2026-09-01 and 2026-10-30.")
}
if (anyNA(evaluation_spy_prices$spy_price) ||
    any(!is.finite(evaluation_spy_prices$spy_price)) ||
    any(evaluation_spy_prices$spy_price <= 0)) {
  stop("Missing or invalid SPY prices in the evaluation period.")
}

# No silently missing stocks/days: every position must be priced on every SPY
# session, otherwise the portfolio value would incorrectly omit that position.
needed_prices <- tidyr::expand_grid(
  symbol = eval_symbols, date = evaluation_spy_prices$date
)
missing_prices <- needed_prices %>%
  anti_join(evaluation_stock_prices, by = c("symbol", "date"))
if (nrow(missing_prices) > 0) {
  stop("Evaluation cache is missing prices for ", nrow(missing_prices),
       " stock-date pair(s). Example: ", missing_prices$symbol[1], " on ",
       as.character(missing_prices$date[1]),
       ". No incomplete portfolio values will be reported.")
}
if (anyNA(evaluation_stock_prices$adjusted) ||
    any(!is.finite(evaluation_stock_prices$adjusted)) ||
    any(evaluation_stock_prices$adjusted <= 0)) {
  stop("Missing or invalid stock prices during evaluation.")
}

start_prices <- evaluation_stock_prices %>%
  filter(date == formation_date) %>%
  select(symbol, start_price = adjusted)
end_prices <- evaluation_stock_prices %>%
  filter(date == evaluation_end_date) %>%
  select(symbol, end_price = adjusted)

make_holdings <- function(holdings, portfolio_name) {
  holdings %>%
    left_join(start_prices, by = "symbol") %>%
    left_join(end_prices, by = "symbol") %>%
    mutate(
      Portfolio = portfolio_name,
      shares = allocation_usd / start_price,
      realized_2m_return = end_price / start_price - 1,
      final_value_usd = shares * end_price,
      gain_usd = final_value_usd - allocation_usd
    )
}
portfolio1_result <- make_holdings(portfolio1, "Portfolio 1 (Subjective Example)")
portfolio2_result <- make_holdings(portfolio2, "Portfolio 2 (XGBoost)")

position_shares <- bind_rows(portfolio1_result, portfolio2_result) %>%
  select(Portfolio, symbol, shares)

# End-of-day marked-to-market value, using the same SPY trading calendar.
wealth_paths <- tidyr::crossing(
  date = evaluation_spy_prices$date,
  position_shares
) %>%
  left_join(evaluation_stock_prices, by = c("date", "symbol")) %>%
  mutate(position_value_usd = shares * adjusted) %>%
  group_by(Portfolio, date) %>%
  summarise(Value_USD = sum(position_value_usd), .groups = "drop")

spy_path <- evaluation_spy_prices %>%
  mutate(
    Portfolio = "Benchmark (SPY)",
    Value_USD = starting_capital * spy_price / first(spy_price)
  ) %>%
  select(Portfolio, date, Value_USD)

comparison_daily <- bind_rows(wealth_paths, spy_path) %>%
  arrange(Portfolio, date) %>%
  group_by(Portfolio) %>%
  mutate(
    Growth_of_1 = Value_USD / first(Value_USD),
    Cumulative_Return_Pct = 100 * (Growth_of_1 - 1)
  ) %>%
  ungroup()

if (anyNA(comparison_daily$Value_USD)) {
  stop("Daily portfolio values contain missing data.")
}
if (any(abs(comparison_daily$Value_USD[comparison_daily$date == formation_date] -
            starting_capital) > 1e-4)) {
  stop("The two portfolios and SPY must each start at $100,000.")
}

summary_2m <- comparison_daily %>%
  group_by(Portfolio) %>%
  summarise(
    Start_Date = as.character(first(date)),
    End_Date = as.character(last(date)),
    Initial_Value_USD = first(Value_USD),
    Final_Value_USD = last(Value_USD),
    Return_Pct = 100 * (last(Value_USD) / first(Value_USD) - 1),
    .groups = "drop"
  ) %>%
  arrange(match(Portfolio, c("Portfolio 1 (Subjective Example)",
                              "Portfolio 2 (XGBoost)", "Benchmark (SPY)")))

cat("\n=== TWO-MONTH EX POST PERFORMANCE: 2026-09-01 TO 2026-10-30 ===\n")
cat("These realized returns are for evaluation only; none was used in selection.\n")
print(summary_2m, n = Inf)

readr::write_csv(portfolio1_result, file.path(proc_dir, "portfolio1_subjective_realized_2m.csv"))
readr::write_csv(portfolio2_result, file.path(proc_dir, "portfolio2_xgboost_realized_2m.csv"))
readr::write_csv(summary_2m, file.path(proc_dir, "portfolio1_vs_portfolio2_vs_spy_2m_summary.csv"))
readr::write_csv(comparison_daily, file.path(proc_dir, "portfolio1_vs_portfolio2_vs_spy_2m_daily.csv"))

plot_two_months <- ggplot(comparison_daily, aes(date, Growth_of_1, color = Portfolio)) +
  geom_line(linewidth = 1.1) +
  labs(
    title = "Subjective Portfolio vs. XGBoost vs. SPY",
    subtitle = "Buy-and-hold, 2026-09-01 close to 2026-10-30 close; $100,000 initial value each",
    x = "Date", y = "Growth of $1", color = "Portfolio"
  ) +
  theme_minimal()

ggsave(file.path(fig_dir, "portfolio1_vs_portfolio2_vs_spy_2m.png"),
       plot_two_months, width = 9, height = 5, dpi = 200)
cat("Saved subjective holdings, two-month comparison tables, and comparison figure.\n")

# ============================================================================
# 21. CLASS 1 PDF DIAGNOSTICS (PRE-CUTOFF 2010-2026-08-31 MONTHLY CHECK)
#     Read-only diagnostic per R_Crash_Course_Assignment.pdf (pp. 27-30);
#     does not modify final_fit or Portfolio 2 selection/weights.
# ============================================================================
p2_tickers <- portfolio2$symbol
cache_2010_file <- file.path(raw_dir, "class1_top10_gspc_2010_20260901.csv")
monthly_raw <- if (file.exists(cache_2010_file)) {
  readr::read_csv(cache_2010_file, show_col_types = FALSE) %>% mutate(date = as.Date(date))
} else {
  tibble()
}

needed_2010 <- c(p2_tickers, "^GSPC")
missing_2010 <- setdiff(needed_2010, unique(monthly_raw$symbol))
if (length(missing_2010) > 0) {
  cat("Downloading missing 2010-2026 monthly series:", paste(missing_2010, collapse = ", "), "\n")
  fetched_2010 <- tq_get(missing_2010, from = "2010-01-01", to = "2026-09-01") %>%
    filter(date <= as_of_date)
  monthly_raw <- bind_rows(monthly_raw, fetched_2010) %>%
    distinct(symbol, date, .keep_all = TRUE) %>%
    arrange(symbol, date)
  readr::write_csv(monthly_raw, cache_2010_file)
}

monthly_stocks <- monthly_raw %>%
  filter(symbol %in% p2_tickers, date <= as_of_date) %>%
  group_by(symbol) %>%
  tq_transmute(select = adjusted, mutate_fun = periodReturn, period = "monthly", col_rename = "stock_return") %>%
  ungroup()

monthly_mkt <- monthly_raw %>%
  filter(symbol == "^GSPC", date <= as_of_date) %>%
  tq_transmute(select = adjusted, mutate_fun = periodReturn, period = "monthly", col_rename = "market_return") %>%
  ungroup()

ret_wide <- monthly_stocks %>%
  pivot_wider(names_from = symbol, values_from = stock_return) %>%
  arrange(date) %>%
  drop_na() %>%
  select(all_of(p2_tickers))

cor_df <- cor(ret_wide) %>%
  as.data.frame() %>%
  rownames_to_column("row_sym") %>%
  pivot_longer(-row_sym, names_to = "col_sym", values_to = "corr")

p_corr <- ggplot(cor_df, aes(factor(col_sym, levels = p2_tickers),
                             factor(row_sym, levels = rev(p2_tickers)), fill = corr)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.2f", corr)), size = 2.8) +
  scale_fill_gradient2(low = "#b2182b", mid = "white", high = "#2166ac", limits = c(-1, 1)) +
  labs(title = "Portfolio 2 Top-10 Monthly Return Correlation (2010-01 to 2026-08-31)",
       x = "", y = "", fill = "Corr") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave(file.path(fig_dir, "class1_top10_corr.png"), p_corr, width = 7, height = 6, dpi = 200)

rf_monthly_pdf <- 0.0432 / 12
stock_metrics <- monthly_stocks %>%
  left_join(monthly_mkt, by = "date") %>%
  mutate(excess_stock = stock_return - rf_monthly_pdf,
         excess_market = market_return - rf_monthly_pdf) %>%
  group_by(symbol) %>%
  summarise(
    Sharpe_Ratio = mean(excess_stock, na.rm = TRUE) / sd(stock_return, na.rm = TRUE),
    Beta = coef(lm(excess_stock ~ excess_market))[2],
    Jensen_Alpha_Annual = (1 + coef(lm(excess_stock ~ excess_market))[1])^12 - 1,
    .groups = "drop"
  )

mu_m <- colMeans(ret_wide)
Sigma_m <- cov(ret_wide)
n_assets <- ncol(ret_wide)
neg_sharpe <- function(w, mu, Sigma, rf) {
  w <- w / sum(w)
  -(sum(w * mu) - rf) / sqrt(as.numeric(t(w) %*% Sigma %*% w))
}
opt_res <- optim(
  par = rep(1 / n_assets, n_assets), fn = neg_sharpe,
  mu = mu_m, Sigma = Sigma_m, rf = rf_monthly_pdf,
  method = "L-BFGS-B", lower = rep(0, n_assets), upper = rep(1, n_assets)
)
w_optim <- opt_res$par / sum(opt_res$par)
opt_exp_ret <- sum(w_optim * mu_m)
opt_vol <- sqrt(as.numeric(t(w_optim) %*% Sigma_m %*% w_optim))
opt_sharpe <- (opt_exp_ret - rf_monthly_pdf) / opt_vol

w_xgb_vec <- portfolio2$weight[match(colnames(ret_wide), portfolio2$symbol)]
xgb_exp_ret <- sum(w_xgb_vec * mu_m)
xgb_vol <- sqrt(as.numeric(t(w_xgb_vec) %*% Sigma_m %*% w_xgb_vec))
xgb_sharpe <- (xgb_exp_ret - rf_monthly_pdf) / xgb_vol

p2_pdf_table <- portfolio2 %>%
  left_join(portfolio %>% select(symbol, predicted_20d_return), by = "symbol") %>%
  mutate(w_optim = w_optim[match(symbol, colnames(ret_wide))]) %>%
  left_join(stock_metrics, by = "symbol") %>%
  left_join(portfolio2_result %>% select(symbol, realized_2m_return, final_value_usd), by = "symbol")

cat("\n=== CLASS 1 PDF DIAGNOSTIC CHECK (PRE-CUTOFF MONTHLY, pp. 27-30) ===\n")
cat("Optimal Portfolio Weights (Standard L-BFGS-B [0, 1]):\n")
print(round(setNames(w_optim, colnames(ret_wide)), 4))
cat(sprintf("PDF L-BFGS-B Max-Sharpe: Exp Monthly Ret=%.4f | Vol=%.4f | Sharpe=%.4f\n",
            opt_exp_ret, opt_vol, opt_sharpe))
cat(sprintf("Portfolio 2 (XGB w_xgb): Exp Monthly Ret=%.4f | Vol=%.4f | Sharpe=%.4f\n",
            xgb_exp_ret, xgb_vol, xgb_sharpe))
print(p2_pdf_table, n = Inf)
readr::write_csv(p2_pdf_table, file.path(proc_dir, "class1_adjusted_p2_holdings_sep_oct_2026.csv"))

# ============================================================================
# 22. FULL POST-CUTOFF OOS BACKTEST THROUGH 2026-10-16 (35 PERIODS)
#     Evaluates the frozen pre-2024 final_fit across all realized 20-day
#     periods before 2026-11-01 to align 1-to-1 with Python Blog Post 9 models.
# ============================================================================
full_prices <- readr::read_csv(stock_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(symbol %in% tickers, date < as.Date("2026-11-01")) %>%
  select(symbol, date, adjusted) %>%
  drop_na(symbol, date, adjusted) %>%
  arrange(symbol, date)

full_spy <- readr::read_csv(spy_file, show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(date < as.Date("2026-11-01")) %>%
  select(date, spy_price = adjusted) %>%
  drop_na(date, spy_price) %>%
  arrange(date) %>%
  mutate(spy_ret = spy_price / lag(spy_price) - 1)

full_features <- full_prices %>%
  group_by(symbol) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(daily_return = adjusted / lag(adjusted) - 1) %>%
  ungroup() %>%
  left_join(full_spy %>% select(date, spy_ret), by = "date") %>%
  group_by(symbol) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    mom_1m = lag(adjusted, 1) / lag(adjusted, 21) - 1,
    mom_3m = lag(adjusted, 1) / lag(adjusted, 63) - 1,
    mom_6m = lag(adjusted, 1) / lag(adjusted, 126) - 1,
    vol_1m = slider::slide_dbl(lag(daily_return), sd, .before = 20, .complete = TRUE),
    ret_5d = lag(adjusted, 1) / lag(adjusted, 6) - 1,
    excess_ret = lag(daily_return - spy_ret, 1)
  ) %>%
  ungroup() %>%
  drop_na(all_of(feature_cols))

full_spy_target <- full_spy %>%
  mutate(target_date = lead(date, horizon),
         spy_return_20d = lead(spy_price, horizon) / spy_price - 1) %>%
  select(date, target_date, spy_return_20d)

full_test <- full_features %>%
  filter(date >= train_cut) %>%
  left_join(full_spy_target, by = "date") %>%
  left_join(full_prices %>% transmute(symbol, target_date = date, price_at_target = adjusted),
            by = c("symbol", "target_date")) %>%
  mutate(target = price_at_target / adjusted - 1) %>%
  drop_na(target, target_date, spy_return_20d) %>%
  select(symbol, date, target_date, target, spy_return_20d, all_of(feature_cols))

full_preds <- bind_cols(full_test, predict(final_fit, full_test))
full_oos_dates <- sort(unique(full_test$date))
full_rebal_dates <- full_oos_dates[seq.int(1L, length(full_oos_dates), by = horizon)]

full_returns <- full_preds %>%
  filter(date %in% full_rebal_dates) %>%
  group_by(date, target_date) %>%
  arrange(desc(.pred), symbol, .by_group = TRUE) %>%
  slice_head(n = 10) %>%
  mutate(weight = positive_weights(.pred)) %>%
  summarise(portfolio_return = sum(weight * target), .groups = "drop") %>%
  left_join(full_spy_target %>% select(date, spy_return = spy_return_20d), by = "date") %>%
  arrange(date) %>%
  mutate(
    cumulative_return = cumprod(1 + portfolio_return),
    spy_cumulative = cumprod(1 + spy_return)
  )

full_ex_r <- full_returns$portfolio_return - rf_per_period
full_ex_m <- full_returns$spy_return - rf_per_period
full_sharpe <- mean(full_ex_r) / sd(full_ex_r) * sqrt(periods_per_year)
full_capm <- lm(full_ex_r ~ full_ex_m)
full_ic <- full_preds %>%
  group_by(date) %>%
  summarise(ic = if (n() >= 3 && sd(.pred) > 0 && sd(target) > 0)
    cor(.pred, target, method = "spearman") else NA_real_, .groups = "drop") %>%
  summarise(mean_ic = mean(ic, na.rm = TRUE)) %>%
  pull(mean_ic)

cat("\n=== FULL POST-CUTOFF OOS SUMMARY (2024-01-02 to 2026-10-16, 35 PERIODS) ===\n")
cat(sprintf("Rebalance periods:        %d (realized %s to %s)\n",
            nrow(full_returns), min(full_returns$target_date), max(full_returns$target_date)))
cat(sprintf("OOS RMSE:                 %.5f | Mean Rank IC: %.4f\n",
            sqrt(mean((full_preds$target - full_preds$.pred)^2)), full_ic))
cat(sprintf("Portfolio cumulative:     %.2f%% | SPY cumulative: %.2f%%\n",
            100 * (tail(full_returns$cumulative_return, 1) - 1),
            100 * (tail(full_returns$spy_cumulative, 1) - 1)))
cat(sprintf("Annualized Sharpe:        %.3f | CAPM Alpha: %.2f%% | Beta: %.3f\n",
            full_sharpe, 100 * unname(coef(full_capm)[1]) * periods_per_year,
            unname(coef(full_capm)[2])))

readr::write_csv(full_returns, file.path(proc_dir, "class1_r_oos_backtest.csv"))
p_full_oos <- ggplot(full_returns, aes(target_date)) +
  geom_line(aes(y = cumulative_return, color = "Class 1 Adjusted XGBoost (R)"), linewidth = 1.1) +
  geom_line(aes(y = spy_cumulative, color = "S&P 500 (SPY)"), linewidth = 1.1) +
  labs(title = "Class 1 Adjusted XGBoost (R) vs. S&P 500 (35 OOS Periods)",
       subtitle = "Frozen pre-2024 fit evaluated through 2026-10-16 (gross)",
       x = "Realized End Date", y = "Growth of $1", color = "") +
  theme_minimal()
ggsave(file.path(fig_dir, "class1_r_oos_backtest.png"), p_full_oos, width = 9, height = 5, dpi = 200)

