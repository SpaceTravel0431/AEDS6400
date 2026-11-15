#!/usr/bin/env python3
"""
02_gradient_boosting_models.py

Implements Blog Post 9's machine learning stock prediction analysis in Python
following the pedagogy and scikit-learn tooling of Class 21:
  1. From-scratch Gradient Boosting residual-fitting verification
     (fit_gradient_boosting / predict_gradient_boosting) matching sklearn.
  2. Validation-set hyperparameter tuning (bias-variance tradeoff across
     max_depth, learning_rate, and n_estimators) with strict label_end_date < 2024-01-01.
  3. Out-of-sample expanding-window backtest (2024-01-02 to 2026-10-16 realized) on 105 stocks comparing:
       - Zero-Excess Forecast (Naive 0 statistical benchmark)
       - Class 1 Adjusted (R Design: 6 Raw Signals, Raw Target, Static Pre-2024, Depth 5, Pos-Weight)
       - Single Regression Tree (DecisionTreeRegressor, Expanding)
       - Random Forest (RandomForestRegressor, Expanding)
       - Improved GBR (Class 21 Tuned Depth 2, Excess Target, Inv-Vol Weight)
       - Simple Benchmarks: Equal-Weight 1/N Universe & S&P 500 (SPY)
"""

import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error


FEATURE_COLS_CLASS1_6 = [
    "c1_mom_1m", "c1_mom_3m", "c1_mom_6m",
    "c1_vol_1m", "c1_ret_5d", "c1_excess_ret",
]

FEATURE_COLS_IMPROVED_11 = [
    "z_mom_1m", "z_mom_3m", "z_mom_6m",
    "z_vol_1m", "z_vol_3m",
    "z_sharpe_1m", "z_sharpe_3m", "z_sharpe_6m",
    "z_ret_5d", "z_excess_ret_20d", "z_beta_60d",
]

FEATURE_LABELS_11 = {
    "z_mom_1m": "1M Momentum (z)",
    "z_mom_3m": "3M Momentum (z)",
    "z_mom_6m": "6M Momentum (z)",
    "z_vol_1m": "1M Volatility (z)",
    "z_vol_3m": "3M Volatility (z)",
    "z_sharpe_1m": "1M Sharpe Proxy (z)",
    "z_sharpe_3m": "3M Sharpe Proxy (z)",
    "z_sharpe_6m": "6M Sharpe Proxy (z)",
    "z_ret_5d": "5D Reversal (z)",
    "z_excess_ret_20d": "20D Excess Return (z)",
    "z_beta_60d": "60D Market Beta (z)",
}


# ---------------------------------------------------------------------------
# 1. Class 21 From-Scratch Gradient Boosting Implementation
# ---------------------------------------------------------------------------
def fit_gradient_boosting(
    X: np.ndarray,
    y: np.ndarray,
    number_trees: int = 50,
    learning_rate: float = 0.05,
    max_depth: int = 2,
    min_leaf: int = 30,
) -> tuple[float, list[DecisionTreeRegressor]]:
    """
    Fits an additive ensemble of shallow regression trees sequentially to
    pseudo-residuals under squared-error loss:
      F_0(x) = mean(y)
      r_i^(m) = y_i - F_{m-1}(x_i)
      F_m(x) = F_{m-1}(x) + eta * h_m(x)
    """
    base_prediction = float(np.mean(y))
    current_prediction = np.full_like(y, base_prediction, dtype=float)
    trees: list[DecisionTreeRegressor] = []

    for _ in range(number_trees):
        residuals = y - current_prediction
        tree = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            random_state=6400,
        )
        tree.fit(X, residuals)
        current_prediction += learning_rate * tree.predict(X)
        trees.append(tree)

    return base_prediction, trees


def predict_gradient_boosting(
    base_prediction: float,
    trees: list[DecisionTreeRegressor],
    X: np.ndarray,
    learning_rate: float = 0.05,
) -> np.ndarray:
    preds = np.full(X.shape[0], base_prediction, dtype=float)
    for tree in trees:
        preds += learning_rate * tree.predict(X)
    return preds


# ---------------------------------------------------------------------------
# 2. Panel Construction & Feature Engineering
# ---------------------------------------------------------------------------
def build_feature_panel(prices_df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """Build Class 1 Adjusted R-design and Class 21 winsorized z-scored features."""
    spy = spy_df[["date", "adjusted"]].sort_values("date").copy()
    spy = spy.rename(columns={"adjusted": "spy_adj"})
    spy["spy_ret_1d"] = spy["spy_adj"].pct_change()
    spy["spy_ret_20d_lag1"] = spy["spy_adj"].shift(1) / spy["spy_adj"].shift(21) - 1.0
    spy["spy_ret_21d_lag1"] = spy["spy_adj"].shift(1) / spy["spy_adj"].shift(22) - 1.0
    spy["spy_ret_63d_lag1"] = spy["spy_adj"].shift(1) / spy["spy_adj"].shift(64) - 1.0
    spy["spy_fwd_20d"] = spy["spy_adj"].shift(-20) / spy["spy_adj"] - 1.0

    df = prices_df.sort_values(["symbol", "date"]).copy()
    df = df.merge(
        spy[[
            "date", "spy_adj", "spy_ret_1d", "spy_ret_20d_lag1",
            "spy_ret_21d_lag1", "spy_ret_63d_lag1", "spy_fwd_20d",
        ]],
        on="date",
        how="left",
    )

    g = df.groupby("symbol", group_keys=False)

    # Daily return
    df["ret_1d"] = g["adjusted"].pct_change()
    df["excess_ret_1d"] = df["ret_1d"] - df["spy_ret_1d"]

    # --- Clean lagged features (all shifted by 1 trading day so strictly causal) ---
    p_lag1 = g["adjusted"].shift(1)
    r_lag1 = g["ret_1d"].shift(1)
    spy_r_lag1 = g["spy_ret_1d"].shift(1)

    df["mom_1m"] = p_lag1 / g["adjusted"].shift(21) - 1.0
    df["mom_3m"] = p_lag1 / g["adjusted"].shift(63) - 1.0
    df["mom_6m"] = p_lag1 / g["adjusted"].shift(126) - 1.0
    df["ret_5d"] = p_lag1 / g["adjusted"].shift(6) - 1.0

    df["vol_1m"] = g["ret_1d"].transform(lambda s: s.shift(1).rolling(20).std())
    df["vol_3m"] = g["ret_1d"].transform(lambda s: s.shift(1).rolling(60).std())

    df["sharpe_1m"] = df["mom_1m"] / (df["vol_1m"] * np.sqrt(20.0) + 1e-8)
    df["sharpe_3m"] = df["mom_3m"] / (df["vol_3m"] * np.sqrt(60.0) + 1e-8)
    vol_6m = g["ret_1d"].transform(lambda s: s.shift(1).rolling(120).std())
    df["sharpe_6m"] = df["mom_6m"] / (vol_6m * np.sqrt(120.0) + 1e-8)

    df["excess_ret_20d"] = df["mom_1m"] - df["spy_ret_20d_lag1"]

    # --- Class 1 Adjusted (code/UPenn_XGBoostStockPrediction_adjusted.R) 6 raw causal signals ---
    # Uses 21-day volatility, true 5-trading-day return (t-6 -> t-1), and unnormalized raw scales.
    df["c1_mom_1m"] = p_lag1 / g["adjusted"].shift(21) - 1.0
    df["c1_mom_3m"] = p_lag1 / g["adjusted"].shift(63) - 1.0
    df["c1_mom_6m"] = p_lag1 / g["adjusted"].shift(126) - 1.0
    df["c1_vol_1m"] = g["ret_1d"].transform(lambda s: s.shift(1).rolling(21).std())
    df["c1_ret_5d"] = p_lag1 / g["adjusted"].shift(6) - 1.0
    df["c1_excess_ret"] = g["excess_ret_1d"].shift(1)

    # Rolling 60-day market beta using lagged daily returns
    df["_r_lag1"] = r_lag1
    df["_spy_r_lag1"] = spy_r_lag1
    cov_60 = (
        df.groupby("symbol")
        .apply(lambda grp: grp["_r_lag1"].rolling(60).cov(grp["_spy_r_lag1"]), include_groups=False)
        .reset_index(level=0, drop=True)
    )
    var_spy_60 = df.groupby("symbol")["_spy_r_lag1"].transform(lambda s: s.rolling(60).var())
    df["beta_60d"] = (cov_60 / (var_spy_60 + 1e-10)).clip(-1.0, 4.0)
    df = df.drop(columns=["_r_lag1", "_spy_r_lag1"])

    # Targets: 20-trading-day forward return from decision close t to t+20
    df["label_end_date"] = g["date"].shift(-20)
    df["target_raw_20d"] = g["adjusted"].shift(-20) / df["adjusted"] - 1.0
    df["target_excess_20d"] = df["target_raw_20d"] - df["spy_fwd_20d"]

    # Cross-sectional z-scoring within each trading date
    raw_for_z = [
        "mom_1m", "mom_3m", "mom_6m",
        "vol_1m", "vol_3m",
        "sharpe_1m", "sharpe_3m", "sharpe_6m",
        "ret_5d", "excess_ret_20d", "beta_60d",
    ]
    for col in raw_for_z:
        z_col = f"z_{col}"
        grp_mean = df.groupby("date")[col].transform("mean")
        grp_sd = df.groupby("date")[col].transform("std").replace(0.0, np.nan)
        df[z_col] = ((df[col] - grp_mean) / grp_sd).clip(-3.5, 3.5)

    return df


# ---------------------------------------------------------------------------
# 3. Validation Tuning (Class 21 Practice 1 & 3)
# ---------------------------------------------------------------------------
def run_validation_tuning(panel: pd.DataFrame, proc_dir: str, tbl_dir: str) -> dict:
    """
    Tune gradient boosting hyperparameters on 2023 H2 validation data strictly
    requiring label_end_date < 2024-01-01 (and pre_train label_end_date < 2023-07-03),
    guaranteeing zero label overlap with the 2024-2026 out-of-sample test set.
    """
    valid_panel = panel.dropna(
        subset=FEATURE_COLS_IMPROVED_11 + ["target_excess_20d", "label_end_date"]
    ).copy()
    pre_train = valid_panel[
        (valid_panel["date"] <= "2023-05-31") & (valid_panel["label_end_date"] < "2023-07-03")
    ]
    val_df = valid_panel[
        (valid_panel["date"] >= "2023-07-03") & (valid_panel["label_end_date"] < "2024-01-01")
    ]
    print(
        f"Validation split (strict label_end_date < 2024-01-01): "
        f"train {pre_train['date'].min()}..{pre_train['date'].max()} (end <= {pre_train['label_end_date'].max()}), "
        f"val {val_df['date'].min()}..{val_df['date'].max()} (end <= {val_df['label_end_date'].max()})."
    )

    X_tr = pre_train[FEATURE_COLS_IMPROVED_11].to_numpy()
    y_tr = pre_train["target_excess_20d"].to_numpy()
    X_val = val_df[FEATURE_COLS_IMPROVED_11].to_numpy()
    y_val = val_df["target_excess_20d"].to_numpy()

    configs = [
        {"max_depth": 1, "learning_rate": 0.03, "label": "Depth 1 (Stumps), lr=0.03"},
        {"max_depth": 2, "learning_rate": 0.03, "label": "Depth 2, lr=0.03"},
        {"max_depth": 3, "learning_rate": 0.05, "label": "Depth 3, lr=0.05"},
        {"max_depth": 5, "learning_rate": 0.05, "label": "Depth 5, lr=0.05 (Original Depth)"},
        {"max_depth": 5, "learning_rate": 0.15, "label": "Depth 5, lr=0.15 (Aggressive)"},
    ]

    tree_checkpoints = [10, 25, 50, 75, 100, 125, 150, 200, 250, 300]
    curve_rows = []
    summary_rows = []
    val_dates = val_df["date"].to_numpy()

    for cfg in configs:
        gbr = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=cfg["learning_rate"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=30,
            subsample=0.7,
            max_features="sqrt",
            random_state=6400,
        )
        gbr.fit(X_tr, y_tr)

        staged_tr = list(gbr.staged_predict(X_tr))
        staged_val = list(gbr.staged_predict(X_val))

        best_rmse = np.inf
        best_n = 10
        best_ic = np.nan

        for m in tree_checkpoints:
            idx = m - 1
            tr_rmse = float(np.sqrt(mean_squared_error(y_tr, staged_tr[idx])))
            val_pred = staged_val[idx]
            val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))

            tmp = pd.DataFrame({"date": val_dates, "pred": val_pred, "y": y_val})
            ics = tmp.groupby("date").apply(
                lambda g: stats.spearmanr(g["pred"], g["y"]).statistic, include_groups=False
            )
            mean_ic = float(ics.mean())

            curve_rows.append({
                "config": cfg["label"],
                "max_depth": cfg["max_depth"],
                "learning_rate": cfg["learning_rate"],
                "n_estimators": m,
                "train_rmse": tr_rmse,
                "val_rmse": val_rmse,
                "val_rank_ic": mean_ic,
            })

            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_n = m
                best_ic = mean_ic

        summary_rows.append({
            "Configuration": cfg["label"],
            "Max Depth": cfg["max_depth"],
            "Learning Rate": cfg["learning_rate"],
            "Best N Trees": best_n,
            "Val RMSE at Best N": round(best_rmse, 5),
            "Val RMSE at 300 Trees": round(
                float(np.sqrt(mean_squared_error(y_val, staged_val[299]))), 5
            ),
            "Val Rank IC at Best N": round(best_ic, 4),
            "_raw_best_rmse": best_rmse,
            "_raw_best_ic": best_ic,
        })

    # Select lowest validation RMSE (tie-broken within 2e-5 by higher Rank IC, then shallower depth)
    min_val_rmse = min(r["_raw_best_rmse"] for r in summary_rows)
    near_best = [r for r in summary_rows if r["_raw_best_rmse"] <= min_val_rmse + 2e-5]
    chosen = max(near_best, key=lambda r: (round(r["_raw_best_ic"], 4), -r["Max Depth"], -r["Best N Trees"]))

    for r in summary_rows:
        r["Selected"] = "Yes" if r["Configuration"] == chosen["Configuration"] else "No"
        del r["_raw_best_rmse"], r["_raw_best_ic"]

    pd.DataFrame(curve_rows).to_csv(
        os.path.join(proc_dir, "validation_tuning_curves.csv"), index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(tbl_dir, "table2_validation_hyperparameters.csv"), index=False
    )

    return {
        "max_depth": int(chosen["Max Depth"]),
        "learning_rate": float(chosen["Learning Rate"]),
        "n_estimators": int(chosen["Best N Trees"]),
        "min_samples_leaf": 30,
        "label": chosen["Configuration"],
    }


# ---------------------------------------------------------------------------
# 4. Portfolio Selection & Performance Evaluation Helpers
# ---------------------------------------------------------------------------
def compute_portfolio_metrics(
    returns_series: np.ndarray,
    spy_series: np.ndarray,
    rf_annual: float = 0.04,
    periods_per_year: float = 252.0 / 20.0,
) -> dict:
    """Compute exact 20-trading-day (12.6 periods/yr) annualized financial metrics."""
    r = np.asarray(returns_series, dtype=float)
    m = np.asarray(spy_series, dtype=float)
    n = len(r)
    rf_per = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0

    wealth = np.cumprod(1.0 + r)
    terminal_val = 100000.0 * float(wealth[-1])
    cum_ret = (float(wealth[-1]) - 1.0) * 100.0
    cagr = (float(wealth[-1]) ** (periods_per_year / n) - 1.0) * 100.0

    ann_vol = float(np.std(r, ddof=1) * np.sqrt(periods_per_year)) * 100.0
    ex_r = r - rf_per
    ex_m = m - rf_per
    sharpe = float((np.mean(ex_r) / np.std(ex_r, ddof=1)) * np.sqrt(periods_per_year))

    slope, intercept, _, _, _ = stats.linregress(ex_m, ex_r)
    alpha_ann = float(intercept * periods_per_year) * 100.0
    beta = float(slope)

    running_peak = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    drawdowns = (wealth / running_peak - 1.0) * 100.0
    max_dd = float(np.min(drawdowns))

    return {
        "Terminal ($100k)": round(terminal_val, 2),
        "Cum Return (%)": round(cum_ret, 2),
        "CAGR (%)": round(cagr, 2),
        "Ann Vol (%)": round(ann_vol, 2),
        "Sharpe": round(sharpe, 2),
        "CAPM Alpha (%)": round(alpha_ann, 2),
        "CAPM Beta": round(beta, 2),
        "Max Drawdown (%)": round(max_dd, 2),
    }


def compute_drift_adjusted_turnover(
    prev_weights: dict[str, float],
    new_weights: dict[str, float],
    realized_returns: dict[str, float],
) -> float:
    """
    Drift prior portfolio weights across the realized 20-day holding window before
    computing one-way rebalance turnover = 0.5 * sum(|w_new - w_drifted|).
    Returns 0.0 on initial deployment (step 0).
    """
    if not prev_weights:
        return 0.0
    grown = {s: w * (1.0 + realized_returns.get(s, 0.0)) for s, w in prev_weights.items()}
    tot_grown = sum(grown.values())
    drifted = {s: v / tot_grown for s, v in grown.items()} if tot_grown > 0 else prev_weights
    all_syms = set(drifted.keys()) | set(new_weights.keys())
    return 0.5 * sum(abs(new_weights.get(s, 0.0) - drifted.get(s, 0.0)) for s in all_syms)


# ---------------------------------------------------------------------------
# 5. Main Out-of-Sample Evaluation (2024-01-02 to 2026-10-16 Realized)
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    base_dir = os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    tbl_dir = os.path.join(base_dir, "results", "tables")
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(tbl_dir, exist_ok=True)

    prices_df = pd.read_csv(os.path.join(raw_dir, "prices_2022_20261101.csv"))
    spy_df = pd.read_csv(os.path.join(raw_dir, "spy_2022_20261101.csv"))
    prices_df = prices_df[prices_df["date"] < "2026-11-01"].copy()
    spy_df = spy_df[spy_df["date"] < "2026-11-01"].copy()

    print("Building panel with Class 1 Adjusted R-design & Class 21 z-scored features...")
    panel = build_feature_panel(prices_df, spy_df)

    # Verify Class 21 from-scratch implementation against sklearn
    check_df = panel[
        (panel["date"] < "2024-01-01") & (panel["label_end_date"] < "2024-01-01")
    ].dropna(subset=FEATURE_COLS_IMPROVED_11 + ["target_excess_20d"]).iloc[:5000]
    X_chk = check_df[FEATURE_COLS_IMPROVED_11].to_numpy()
    y_chk = check_df["target_excess_20d"].to_numpy()

    b0, my_trees = fit_gradient_boosting(
        X_chk, y_chk, number_trees=50, learning_rate=0.05, max_depth=2, min_leaf=30
    )
    my_pred = predict_gradient_boosting(b0, my_trees, X_chk, learning_rate=0.05)

    sk_gbr = GradientBoostingRegressor(
        n_estimators=50, learning_rate=0.05, max_depth=2, min_samples_leaf=30, random_state=6400
    )
    sk_gbr.fit(X_chk, y_chk)
    sk_pred = sk_gbr.predict(X_chk)
    max_diff = float(np.max(np.abs(my_pred - sk_pred)))
    print(f"Class 21 from-scratch GBR vs sklearn max prediction diff: {max_diff:.2e}")

    # Run validation tuning strictly requiring label_end_date < 2024-01-01
    tuned_params = run_validation_tuning(panel, proc_dir, tbl_dir)
    print(f"Validation complete. Selected Improved GBR params: {tuned_params}")

    # Non-overlapping 20-trading-day OOS schedule: rebalances 2024-01-02..2026-09-18 (realized ..2026-10-16)
    all_dates = sorted(spy_df["date"].unique())
    oos_dates_all = [d for d in all_dates if "2024-01-01" <= d <= "2026-10-30"]
    rebal_indices = list(range(0, len(oos_dates_all) - 20, 20))
    rebal_dates = [oos_dates_all[i] for i in rebal_indices]
    last_realized_date = all_dates[all_dates.index(rebal_dates[-1]) + 20]
    print(
        f"Out-of-sample backtest spans {len(rebal_dates)} non-overlapping 20-day periods "
        f"(rebalances {rebal_dates[0]} to {rebal_dates[-1]}, realized through {last_realized_date})."
    )

    # Static pre-2024 training + expanding-window quarterly retraining with explicit label_end_date guards
    all_needed_cols = list(set(
        FEATURE_COLS_CLASS1_6 + FEATURE_COLS_IMPROVED_11 + [
            "label_end_date", "target_raw_20d", "target_excess_20d", "vol_1m", "spy_fwd_20d"
        ]
    ))

    static_train_c1 = panel[
        (panel["date"] < "2024-01-01") & (panel["label_end_date"] < "2024-01-01")
    ].dropna(subset=FEATURE_COLS_CLASS1_6 + ["target_raw_20d"])
    model_c1_adjusted = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_samples_leaf=10,
        random_state=123,
    )
    model_c1_adjusted.fit(
        static_train_c1[FEATURE_COLS_CLASS1_6].to_numpy(),
        static_train_c1["target_raw_20d"].to_numpy(),
    )

    oos_records = []
    pred_rows = {
        "Zero-Excess Forecast (Naive 0)": [],
        "Class 1 Adjusted (R Design)": [],
        "Single Tree (Depth 3, Expanding)": [],
        "Random Forest (200 Trees, Expanding)": [],
        "Improved GBR (Tuned, Expanding)": [],
    }
    portfolio_models = [
        "Class 1 Adjusted (R Design)",
        "Single Tree (Depth 3, Expanding)",
        "Random Forest (200 Trees, Expanding)",
        "Improved GBR (Tuned, Expanding)",
        "Equal-Weight (1/N)",
        "SPY Benchmark",
    ]
    prev_weights = {name: {} for name in portfolio_models}
    prev_realized_map: dict[str, float] = {}
    imp_list_gbr = []
    imp_list_rf = []

    model_tree = None
    model_rf = None
    model_improved_gbr = None

    for step_idx, reb_date in enumerate(rebal_dates):
        if step_idx % 3 == 0:
            exp_train = panel[panel["label_end_date"] < reb_date].dropna(
                subset=FEATURE_COLS_IMPROVED_11 + ["target_excess_20d"]
            )
            X_exp = exp_train[FEATURE_COLS_IMPROVED_11].to_numpy()
            y_exp = exp_train["target_excess_20d"].to_numpy()

            model_tree = DecisionTreeRegressor(
                max_depth=3, min_samples_leaf=40, random_state=6400
            )
            model_tree.fit(X_exp, y_exp)

            model_rf = RandomForestRegressor(
                n_estimators=200,
                max_depth=5,
                min_samples_leaf=30,
                max_features="sqrt",
                n_jobs=-1,
                random_state=6400,
            )
            model_rf.fit(X_exp, y_exp)
            imp_list_rf.append(model_rf.feature_importances_)

            model_improved_gbr = GradientBoostingRegressor(
                n_estimators=tuned_params["n_estimators"],
                learning_rate=tuned_params["learning_rate"],
                max_depth=tuned_params["max_depth"],
                min_samples_leaf=tuned_params["min_samples_leaf"],
                subsample=0.7,
                max_features="sqrt",
                random_state=6400,
            )
            model_improved_gbr.fit(X_exp, y_exp)
            imp_list_gbr.append(model_improved_gbr.feature_importances_)

        cross = panel[panel["date"] == reb_date].dropna(subset=all_needed_cols).copy()
        realized_end_date = str(cross["label_end_date"].iloc[0])
        spy_fwd = float(cross["spy_fwd_20d"].iloc[0])
        y_ex_true = cross["target_excess_20d"].to_numpy()

        # Statistical benchmark: zero-excess forecast RMSE on identical observations
        pred_rows["Zero-Excess Forecast (Naive 0)"].append({
            "rmse": float(np.sqrt(np.mean(y_ex_true ** 2))),
            "mse": float(np.mean(y_ex_true ** 2)),
            "rank_ic": np.nan,
            "beat_spy": np.nan,
            "top10_hit_rate": np.nan,
        })

        preds_map = {
            "Class 1 Adjusted (R Design)": model_c1_adjusted.predict(
                cross[FEATURE_COLS_CLASS1_6].to_numpy()
            ),
            "Single Tree (Depth 3, Expanding)": model_tree.predict(
                cross[FEATURE_COLS_IMPROVED_11].to_numpy()
            ),
            "Random Forest (200 Trees, Expanding)": model_rf.predict(
                cross[FEATURE_COLS_IMPROVED_11].to_numpy()
            ),
            "Improved GBR (Tuned, Expanding)": model_improved_gbr.predict(
                cross[FEATURE_COLS_IMPROVED_11].to_numpy()
            ),
        }

        row_out = {
            "rebalance_date": reb_date,
            "realized_end_date": realized_end_date,
            "SPY Benchmark": spy_fwd,
            "SPY Benchmark_net": spy_fwd,
            "SPY Benchmark_turnover": 0.0,
        }

        # Equal-Weight (1/N) portfolio with drift-adjusted turnover & 10 bps cost
        n_univ = len(cross)
        ew_w_dict = {sym: 1.0 / n_univ for sym in cross["symbol"]}
        ew_to = compute_drift_adjusted_turnover(prev_weights["Equal-Weight (1/N)"], ew_w_dict, prev_realized_map)
        prev_weights["Equal-Weight (1/N)"] = ew_w_dict
        ew_ret = float(cross["target_raw_20d"].mean())
        row_out["Equal-Weight (1/N)"] = ew_ret
        row_out["Equal-Weight (1/N)_net"] = ew_ret - 0.0010 * ew_to
        row_out["Equal-Weight (1/N)_turnover"] = ew_to

        for m_name, p_vec in preds_map.items():
            cross["_pred"] = p_vec
            top10 = cross.sort_values("_pred", ascending=False).head(10).copy()

            if m_name == "Improved GBR (Tuned, Expanding)":
                inv_vol = 1.0 / (top10["vol_1m"].to_numpy() + 1e-6)
                w_vec = inv_vol / inv_vol.sum()
            elif m_name in ("Single Tree (Depth 3, Expanding)", "Random Forest (200 Trees, Expanding)"):
                w_vec = np.full(len(top10), 1.0 / len(top10))
            else:
                p_pos = np.maximum(top10["_pred"].to_numpy(), 0.0)
                w_vec = p_pos / p_pos.sum() if p_pos.sum() > 0 else np.full(len(top10), 1.0 / len(top10))

            new_w_dict = dict(zip(top10["symbol"], w_vec))
            turnover = compute_drift_adjusted_turnover(prev_weights[m_name], new_w_dict, prev_realized_map)
            prev_weights[m_name] = new_w_dict

            port_ret = float(np.sum(w_vec * top10["target_raw_20d"].to_numpy()))
            port_ret_net = port_ret - 0.0010 * turnover
            row_out[m_name] = port_ret
            row_out[f"{m_name}_net"] = port_ret_net
            row_out[f"{m_name}_turnover"] = turnover

            rank_ic = float(stats.spearmanr(p_vec, y_ex_true).statistic)
            row_out[f"{m_name}_ic"] = rank_ic

            if m_name in pred_rows:
                mse_val = np.nan if m_name == "Class 1 Adjusted (R Design)" else float(mean_squared_error(y_ex_true, p_vec))
                rmse_val = np.nan if m_name == "Class 1 Adjusted (R Design)" else float(np.sqrt(mse_val))
                pred_rows[m_name].append({
                    "rmse": rmse_val,
                    "mse": mse_val,
                    "rank_ic": rank_ic,
                    "beat_spy": float(port_ret > spy_fwd),
                    "top10_hit_rate": float((top10["target_raw_20d"] > spy_fwd).mean()),
                })

        # Store realized holding-period stock returns for drift-adjusting weights at next rebalance
        prev_realized_map = dict(zip(cross["symbol"], cross["target_raw_20d"]))
        oos_records.append(row_out)

    oos_df = pd.DataFrame(oos_records)

    # Save period-level gross & net returns + cumulative equity curves & drawdowns
    for col in portfolio_models:
        for suffix in ("", "_net"):
            r_col = f"{col}{suffix}"
            wealth = 100000.0 * (1.0 + oos_df[r_col]).cumprod()
            oos_df[f"{r_col}_wealth"] = wealth
            peak = np.maximum.accumulate(np.insert(wealth.to_numpy(), 0, 100000.0))[1:]
            oos_df[f"{r_col}_dd"] = (wealth.to_numpy() / peak - 1.0) * 100.0

    oos_df.to_csv(os.path.join(proc_dir, "oos_monthly_returns_2024_2026.csv"), index=False)

    # --- Table 3: Fair Out-of-Sample Statistical Performance (Same Target & Test Panel) ---
    stat_rows = []
    for m_name, rows in pred_rows.items():
        rdf = pd.DataFrame(rows)
        ic_vals = rdf["rank_ic"].dropna().to_numpy()
        ic_mean = float(np.mean(ic_vals)) if len(ic_vals) > 0 else np.nan
        ic_t = float(ic_mean / (np.std(ic_vals, ddof=1) / np.sqrt(len(ic_vals)))) if len(ic_vals) > 1 else np.nan
        rmse_mean = float(rdf["rmse"].dropna().mean()) if rdf["rmse"].notna().any() else np.nan
        mse_mean = float(rdf["mse"].dropna().mean()) if rdf["mse"].notna().any() else np.nan

        if m_name == "Class 1 Adjusted (R Design)":
            target_type = "20D Raw Return"
        else:
            target_type = "20D Market-Excess"

        stat_rows.append({
            "Model": m_name,
            "Target Type": target_type,
            "Mean Period RMSE": f"{rmse_mean:.5f}" if not np.isnan(rmse_mean) else "— (Raw Target)",
            "Mean Period MSE": f"{mse_mean:.6f}" if not np.isnan(mse_mean) else "—",
            "Mean Rank IC": f"{ic_mean:+.4f}" if not np.isnan(ic_mean) else "—",
            "IC t-stat": f"{ic_t:.2f}" if not np.isnan(ic_t) else "—",
            "Stock Hit Rate vs SPY (%)": f"{rdf['top10_hit_rate'].mean()*100:.1f}" if rdf["top10_hit_rate"].notna().any() else "—",
            "Periods > SPY (%)": f"{rdf['beat_spy'].mean()*100:.1f}" if rdf["beat_spy"].notna().any() else "—",
        })
    tbl3 = pd.DataFrame(stat_rows)
    tbl3.to_csv(os.path.join(tbl_dir, "table3_statistical_performance.csv"), index=False)

    # --- Table 4: Economic Investment Performance (Gross & Net 10 bps, 12.6 Periods/Year) ---
    econ_rows = []
    spy_ret_vec = oos_df["SPY Benchmark"].to_numpy()
    for col in portfolio_models:
        mg = compute_portfolio_metrics(oos_df[col].to_numpy(), spy_ret_vec)
        mn = compute_portfolio_metrics(oos_df[f"{col}_net"].to_numpy(), spy_ret_vec)
        # Average ongoing rebalance turnover across the 34 rebalances (steps 1..34)
        avg_to = float(oos_df[f"{col}_turnover"].iloc[1:].mean() * 100.0) if len(oos_df) > 1 else 0.0
        econ_rows.append({
            "Strategy": col,
            "Gross ($100k)": round(mg["Terminal ($100k)"], 0),
            "Net ($100k)": round(mn["Terminal ($100k)"], 0),
            "Gross CAGR (%)": mg["CAGR (%)"],
            "Net CAGR (%)": mn["CAGR (%)"],
            "Ann Vol (%)": mn["Ann Vol (%)"],
            "Net Sharpe": mn["Sharpe"],
            "Net Alpha (%)": mn["CAPM Alpha (%)"],
            "Beta": mn["CAPM Beta"],
            "Max DD Net (%)": mn["Max Drawdown (%)"],
            "Turnover (%)": round(avg_to, 1),
        })
    tbl4 = pd.DataFrame(econ_rows)
    tbl4.to_csv(os.path.join(tbl_dir, "table4_economic_performance.csv"), index=False)

    # --- Mean Out-of-Sample Feature Importances ---
    avg_imp_gbr = np.mean(imp_list_gbr, axis=0)
    avg_imp_rf = np.mean(imp_list_rf, axis=0)
    imp_df = pd.DataFrame({
        "feature": FEATURE_COLS_IMPROVED_11,
        "label": [FEATURE_LABELS_11[c] for c in FEATURE_COLS_IMPROVED_11],
        "gbr_importance": avg_imp_gbr,
        "rf_importance": avg_imp_rf,
    }).sort_values("gbr_importance", ascending=False)
    imp_df.to_csv(os.path.join(proc_dir, "feature_importances.csv"), index=False)

    print(f"\nCompleted Class 21 Python modeling in {time.time() - t0:.1f}s.")
    print("\n--- Table 2: Validation Hyperparameter Tuning ---")
    print(pd.read_csv(os.path.join(tbl_dir, "table2_validation_hyperparameters.csv")).to_string(index=False))
    print("\n--- Table 3: Fair OOS Statistical Performance (2024-01 to 2026-10-16) ---")
    print(tbl3.to_string(index=False))
    print("\n--- Table 4: OOS Economic Performance (Gross & Net 10 bps, 12.6 Periods/Yr) ---")
    print(tbl4.to_string(index=False))


if __name__ == "__main__":
    main()
