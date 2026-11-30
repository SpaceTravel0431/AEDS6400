#!/usr/bin/env python3
"""
02_train_and_eval.py

Trains and evaluates four leak-free hedonic pricing pipelines on 2023–2025
City of Chicago single-family home sales:
  1. Core Hedonic OLS (simple linear benchmark)
  2. Ridge Regression (full-feature L2-regularized linear ML)
  3. Random Forest Regressor (bagged tree ensemble)
  4. HistGradientBoosting Regressor (boosted trees with native categoricals)

All imputation (grouped community medians), scaling, encoding, and 5-fold
cross-validation hyperparameter tuning run strictly inside the 2023–2024
training window. The 2025 sample is held out until final single-pass testing
for both predictive accuracy and IAAO vertical/horizontal valuation equity.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from pipeline_utils import (  # noqa: E402
    CORE_CAT_COLS,
    CORE_NUM_COLS,
    FULL_CAT_COLS,
    FULL_NUM_COLS,
    GroupMedianImputer,
    compute_iaao_and_accuracy_metrics,
    prepare_feature_frame,
)

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(SCRIPT_DIR)
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TBL_DIR = os.path.join(BASE_DIR, "results", "tables")
RANDOM_STATE = 6400


def build_core_ols_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", CORE_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CORE_CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("imputer", GroupMedianImputer(group_col="township_name", num_cols=CORE_NUM_COLS)),
        ("prep", pre),
        ("model", LinearRegression()),
    ])


def build_ridge_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FULL_NUM_COLS),
            (
                "cat",
                OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist"),
                FULL_CAT_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("imputer", GroupMedianImputer(group_col="chicago_community_area_name", num_cols=FULL_NUM_COLS)),
        ("prep", pre),
        ("model", Ridge()),
    ])


def build_rf_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FULL_NUM_COLS),
            (
                "cat",
                OneHotEncoder(
                    min_frequency=50,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                FULL_CAT_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("imputer", GroupMedianImputer(group_col="chicago_community_area_name", num_cols=FULL_NUM_COLS)),
        ("prep", pre),
        ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def build_hgb_pipeline() -> Pipeline:
    cat_indices = list(range(len(FULL_NUM_COLS), len(FULL_NUM_COLS) + len(FULL_CAT_COLS)))
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", FULL_NUM_COLS),
            (
                "cat",
                OrdinalEncoder(
                    min_frequency=15,
                    max_categories=200,
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                FULL_CAT_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("imputer", GroupMedianImputer(group_col="chicago_community_area_name", num_cols=FULL_NUM_COLS)),
        ("prep", pre),
        (
            "model",
            HistGradientBoostingRegressor(
                categorical_features=cat_indices,
                random_state=RANDOM_STATE,
                early_stopping=False,
            ),
        ),
    ])


def extract_cv_rows(model_name: str, grid_search: GridSearchCV, stage_label: str) -> list[dict]:
    res = grid_search.cv_results_
    rows = []
    for i, params in enumerate(res["params"]):
        clean_params = {k.replace("model__", ""): v for k, v in params.items()}
        rows.append({
            "model": model_name,
            "stage": stage_label,
            "params": str(clean_params),
            "cv_rmse": float(-res["mean_test_score"][i]),
            "cv_std": float(res["std_test_score"][i]),
        })
    return rows


def compute_oof_duan_smearing(estimator: Pipeline, X_train: pd.DataFrame, y_train: np.ndarray, cv: KFold) -> tuple[float, float]:
    """
    Computes out-of-fold CV predictions on the training window to
    obtain an out-of-fold Duan smearing correction factor and pooled CV Log-RMSE.
    """
    oof_pred = cross_val_predict(estimator, X_train, y_train, cv=cv, n_jobs=1)
    cv_rmse = float(np.sqrt(np.mean((y_train - oof_pred) ** 2)))
    duan = float(np.mean(np.exp(y_train - oof_pred)))
    return cv_rmse, duan


def build_decile_equity_table(pred_df: pd.DataFrame, model_keys: list[tuple[str, str]]) -> pd.DataFrame:
    df = pred_df.copy()
    df["decile"] = pd.qcut(df["sale_price"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    rows = []
    for dec, sub in df.groupby("decile", observed=True):
        row = {
            "decile": str(dec),
            "decile_num": int(str(dec)[1:]),
            "n": int(len(sub)),
            "median_actual_price": float(sub["sale_price"].median()),
            "min_actual_price": float(sub["sale_price"].min()),
            "max_actual_price": float(sub["sale_price"].max()),
        }
        for label, slug in model_keys:
            ratios = sub[f"ratio_{slug}"]
            ape_pct = np.abs(sub[f"pred_price_{slug}"] - sub["sale_price"]) / sub["sale_price"] * 100.0
            row[f"median_ratio_{slug}"] = float(ratios.median())
            row[f"mdape_{slug}"] = float(np.median(ape_pct))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("decile_num").reset_index(drop=True)


def main() -> None:
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(TBL_DIR, exist_ok=True)

    data_path = os.path.join(PROC_DIR, "chicago_sf_sales_2023_2025.csv")
    df = pd.read_csv(data_path, dtype={"pin": str, "nbhd": str, "class": str}, low_memory=False)

    train_df = df[df["year"].isin([2023, 2024])].copy().reset_index(drop=True)
    test_df = df[df["year"] == 2025].copy().reset_index(drop=True)
    print(f"Loaded {len(df):,} clean sales | Train (2023–2024): {len(train_df):,} | Test (2025): {len(test_df):,}")

    X_train_core = prepare_feature_frame(train_df, CORE_NUM_COLS, CORE_CAT_COLS)
    X_test_core = prepare_feature_frame(test_df, CORE_NUM_COLS, CORE_CAT_COLS)

    X_train_full = prepare_feature_frame(train_df, FULL_NUM_COLS, FULL_CAT_COLS)
    X_test_full = prepare_feature_frame(test_df, FULL_NUM_COLS, FULL_CAT_COLS)

    y_train = train_df["log_sale_price"].to_numpy(dtype=float)
    y_test = test_df["log_sale_price"].to_numpy(dtype=float)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_cv_rows: list[dict] = []
    tuning_summary_rows: list[dict] = []
    fitted_artifacts: dict[str, dict] = {}

    # 1. Core Hedonic OLS (Simple Benchmark)
    print("\n[1/4] Evaluating Core Hedonic OLS...")
    t0 = time.time()
    core_ols = build_core_ols_pipeline()
    ols_cv_rmse, ols_duan = compute_oof_duan_smearing(core_ols, X_train_core, y_train, cv)
    core_ols.fit(X_train_core, y_train)
    ols_time = time.time() - t0
    tuning_summary_rows.append({
        "Model": "Core Hedonic OLS",
        "Tuning Grid (Train Only)": "None (7 core vars + Township)",
        "Selected Hyperparameters": "OLS (Closed-Form)",
        "CV Log-RMSE": f"{ols_cv_rmse:.4f}",
        "Train OOF Duan": f"{ols_duan:.4f}",
        "CV Tuning & Fit Time (s)": f"{ols_time:.1f}",
    })
    fitted_artifacts["core_ols"] = {"pipeline": core_ols, "duan": ols_duan, "cv_rmse": ols_cv_rmse}
    print(f"  Core OLS CV Log-RMSE = {ols_cv_rmse:.4f} | Duan = {ols_duan:.4f} | {ols_time:.1f}s")

    # 2. Ridge Regression
    print("\n[2/4] Tuning Ridge Regression (5-fold CV)...")
    t0 = time.time()
    ridge_grid = GridSearchCV(
        build_ridge_pipeline(),
        param_grid={"model__alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    ridge_grid.fit(X_train_full, y_train)
    all_cv_rows.extend(extract_cv_rows("Ridge Regression", ridge_grid, "Grid"))
    ridge_best = ridge_grid.best_estimator_
    ridge_cv_rmse, ridge_duan = compute_oof_duan_smearing(ridge_best, X_train_full, y_train, cv)
    ridge_time = time.time() - t0
    best_alpha = ridge_grid.best_params_["model__alpha"]
    tuning_summary_rows.append({
        "Model": "Ridge Regression",
        "Tuning Grid (Train Only)": "alpha in {0.3, ..., 1000} (8)",
        "Selected Hyperparameters": f"alpha={best_alpha}",
        "CV Log-RMSE": f"{ridge_cv_rmse:.4f}",
        "Train OOF Duan": f"{ridge_duan:.4f}",
        "CV Tuning & Fit Time (s)": f"{ridge_time:.1f}",
    })
    fitted_artifacts["ridge"] = {
        "pipeline": ridge_best, "duan": ridge_duan, "cv_rmse": ridge_cv_rmse, "best_params": ridge_grid.best_params_,
    }
    print(f"  Best Ridge alpha={best_alpha} | CV Log-RMSE = {ridge_cv_rmse:.4f} | Duan = {ridge_duan:.4f} | {ridge_time:.1f}s")

    # 3. Random Forest Regressor
    print("\n[3/4] Tuning Random Forest Regressor (5-fold CV, 18 configs)...")
    t0 = time.time()
    rf_grid = GridSearchCV(
        build_rf_pipeline(),
        param_grid={
            "model__max_depth": [14, 24, None],
            "model__min_samples_leaf": [2, 5, 12],
            "model__max_features": [0.33, 0.5],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    rf_grid.fit(X_train_full, y_train)
    all_cv_rows.extend(extract_cv_rows("Random Forest", rf_grid, "Grid"))
    rf_best = rf_grid.best_estimator_
    rf_cv_rmse, rf_duan = compute_oof_duan_smearing(rf_best, X_train_full, y_train, cv)
    rf_time = time.time() - t0
    rf_p = {k.replace("model__", ""): v for k, v in rf_grid.best_params_.items()}
    tuning_summary_rows.append({
        "Model": "Random Forest",
        "Tuning Grid (Train Only)": "depth x leaf x max_feat (18)",
        "Selected Hyperparameters": (
            f"depth={rf_p['max_depth']}, leaf={rf_p['min_samples_leaf']}, feat={rf_p['max_features']}"
        ),
        "CV Log-RMSE": f"{rf_cv_rmse:.4f}",
        "Train OOF Duan": f"{rf_duan:.4f}",
        "CV Tuning & Fit Time (s)": f"{rf_time:.1f}",
    })
    fitted_artifacts["random_forest"] = {
        "pipeline": rf_best, "duan": rf_duan, "cv_rmse": rf_cv_rmse, "best_params": rf_grid.best_params_,
    }
    print(f"  Best RF {rf_p} | CV Log-RMSE = {rf_cv_rmse:.4f} | Duan = {rf_duan:.4f} | {rf_time:.1f}s")

    # 4. HistGradientBoosting Regressor (Two-stage CV strictly inside 2023–2024 train)
    print("\n[4/4] Tuning HistGradientBoosting Regressor (5-fold CV, 2-stage)...")
    t0 = time.time()
    hgb_stage1 = GridSearchCV(
        build_hgb_pipeline(),
        param_grid={
            "model__learning_rate": [0.03, 0.05, 0.08],
            "model__max_leaf_nodes": [31, 63, 127],
            "model__max_iter": [300, 500],
            "model__min_samples_leaf": [20],
            "model__l2_regularization": [2.0],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=False,
    )
    hgb_stage1.fit(X_train_full, y_train)
    all_cv_rows.extend(extract_cv_rows("HistGradientBoosting", hgb_stage1, "Stage1"))

    s1_df = pd.DataFrame({
        "score": hgb_stage1.cv_results_["mean_test_score"],
        "params": hgb_stage1.cv_results_["params"],
    }).sort_values("score", ascending=False)
    top2_combos = s1_df.head(2)["params"].tolist()
    stage2_grid = []
    for base_p in top2_combos:
        for min_leaf in [20, 50]:
            for l2_reg in [0.1, 2.0, 10.0]:
                stage2_grid.append({
                    "model__learning_rate": [base_p["model__learning_rate"]],
                    "model__max_leaf_nodes": [base_p["model__max_leaf_nodes"]],
                    "model__max_iter": [base_p["model__max_iter"]],
                    "model__min_samples_leaf": [min_leaf],
                    "model__l2_regularization": [l2_reg],
                })

    hgb_stage2 = GridSearchCV(
        build_hgb_pipeline(),
        param_grid=stage2_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    hgb_stage2.fit(X_train_full, y_train)
    all_cv_rows.extend(extract_cv_rows("HistGradientBoosting", hgb_stage2, "Stage2"))
    hgb_best = hgb_stage2.best_estimator_
    hgb_cv_rmse, hgb_duan = compute_oof_duan_smearing(hgb_best, X_train_full, y_train, cv)
    hgb_time = time.time() - t0
    hg_p = {k.replace("model__", ""): v for k, v in hgb_stage2.best_params_.items()}
    tuning_summary_rows.append({
        "Model": "HistGradientBoosting",
        "Tuning Grid (Train Only)": "lr x leaves x iter x leaf x l2 (30)",
        "Selected Hyperparameters": (
            f"lr={hg_p['learning_rate']}, leaves={hg_p['max_leaf_nodes']}, "
            f"iter={hg_p['max_iter']}, min_leaf={hg_p['min_samples_leaf']}, l2={hg_p['l2_regularization']}"
        ),
        "CV Log-RMSE": f"{hgb_cv_rmse:.4f}",
        "Train OOF Duan": f"{hgb_duan:.4f}",
        "CV Tuning & Fit Time (s)": f"{hgb_time:.1f}",
    })
    fitted_artifacts["hist_gbr"] = {
        "pipeline": hgb_best, "duan": hgb_duan, "cv_rmse": hgb_cv_rmse, "best_params": hgb_stage2.best_params_,
    }
    print(f"  Best HistGBR {hg_p} | CV Log-RMSE = {hgb_cv_rmse:.4f} | Duan = {hgb_duan:.4f} | {hgb_time:.1f}s")

    # Save CV records & Table 2
    pd.DataFrame(all_cv_rows).to_csv(os.path.join(PROC_DIR, "cv_grid_results.csv"), index=False)
    tbl2 = pd.DataFrame(tuning_summary_rows)
    tbl2.to_csv(os.path.join(TBL_DIR, "table2_cv_tuning.csv"), index=False)

    # -----------------------------------------------------------------------
    # Single-Pass 2025 Out-of-Sample Evaluation
    # -----------------------------------------------------------------------
    print("\n--- 2025 Out-of-Sample Accuracy & IAAO Valuation Equity ---")
    eval_specs = [
        ("Core Hedonic OLS", "core_ols", X_test_core),
        ("Ridge Regression", "ridge", X_test_full),
        ("Random Forest", "random_forest", X_test_full),
        ("HistGradientBoosting", "hist_gbr", X_test_full),
    ]

    pred_out = test_df[[
        "pin", "year", "sale_date", "sale_price", "log_sale_price",
        "lat", "lon", "dist_lake_km", "dist_loop_km", "char_bldg_sf",
        "house_age", "township_name", "chicago_community_area_name",
    ]].copy()

    tbl3_rows = []
    for label, slug, X_te in eval_specs:
        art = fitted_artifacts[slug]
        y_pred_log = art["pipeline"].predict(X_te)
        duan = art["duan"]
        p_pred = duan * np.exp(y_pred_log)

        pred_out[f"pred_log_{slug}"] = y_pred_log
        pred_out[f"pred_price_{slug}"] = p_pred
        pred_out[f"ratio_{slug}"] = p_pred / pred_out["sale_price"].to_numpy()

        m = compute_iaao_and_accuracy_metrics(y_test, y_pred_log, duan)
        tbl3_rows.append({
            "Model": label,
            "CV Log-RMSE": f"{art['cv_rmse']:.4f}",
            "Test Log-RMSE": f"{m['test_log_rmse']:.4f}",
            "Test Log-R2": f"{m['test_r2']:.4f}",
            "MdAPE (%)": f"{m['mdape_pct']:.2f}%",
            "Dollar MAE": f"${m['dollar_mae']:,.0f}",
            "COD (%)": f"{m['cod_pct']:.2f}%",
            "PRD": f"{m['prd']:.3f}",
            "PRB": f"{m['prb']:+.3f}",
        })

    tbl3 = pd.DataFrame(tbl3_rows)
    tbl3.to_csv(os.path.join(TBL_DIR, "table3_oos_performance_and_equity.csv"), index=False)
    print(tbl3.to_string(index=False))

    pred_out.to_csv(os.path.join(PROC_DIR, "oos_predictions_2025.csv"), index=False)

    decile_df = build_decile_equity_table(
        pred_out,
        [(label, slug) for label, slug, _ in eval_specs],
    )
    decile_df.to_csv(os.path.join(PROC_DIR, "oos_decile_equity_2025.csv"), index=False)
    print("\n2025 Sale-Price Decile Median Ratios (Predicted / Actual):")
    ratio_cols = ["decile", "n", "median_actual_price"] + [f"median_ratio_{s}" for _, s, _ in eval_specs]
    print(decile_df[ratio_cols].round(3).to_string(index=False))

    # -----------------------------------------------------------------------
    # Same-Model Ridge Ablation (Core -> Rich Structural -> Full Spatial)
    # -----------------------------------------------------------------------
    print("\n--- Same-Model Ridge Ablation (2023–2024 CV Tuned -> 2025 OOS) ---")
    struct_num_cols = [
        "log_bldg_sf", "log_land_sf", "char_bldg_sf", "char_land_sf",
        "house_age", "char_beds", "char_rooms", "total_baths", "char_frpl",
        "sf_per_room", "bldg_to_land_ratio", "sale_month_sin", "sale_month_cos",
    ]
    struct_cat_cols = [
        "township_name", "class", "char_type_resd", "char_ext_wall",
        "char_bsmt", "char_bsmt_fin", "char_heat", "char_air", "char_gar1_size",
        "char_repair_cnd", "char_cnst_qlty", "char_attic_fnsh", "char_porch",
    ]

    def fit_ablation_ridge(num_c: list[str], cat_c: list[str], grp_col: str) -> tuple[float, float, dict]:
        Xtr_a = prepare_feature_frame(train_df, num_c, cat_c)
        Xte_a = prepare_feature_frame(test_df, num_c, cat_c)
        pre_a = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_c),
                ("cat", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist"), cat_c),
            ],
            remainder="drop",
        )
        pipe_a = Pipeline([
            ("imputer", GroupMedianImputer(group_col=grp_col, num_cols=num_c)),
            ("prep", pre_a),
            ("model", Ridge()),
        ])
        gs_a = GridSearchCV(
            pipe_a,
            param_grid={"model__alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
        )
        gs_a.fit(Xtr_a, y_train)
        best_a = gs_a.best_estimator_
        cv_rmse_a, duan_a = compute_oof_duan_smearing(best_a, Xtr_a, y_train, cv)
        m_a = compute_iaao_and_accuracy_metrics(y_test, best_a.predict(Xte_a), duan_a)
        return float(gs_a.best_params_["model__alpha"]), cv_rmse_a, m_a

    abl_a_alpha, abl_a_cv, abl_a_m = fit_ablation_ridge(CORE_NUM_COLS, CORE_CAT_COLS, "township_name")
    abl_b_alpha, abl_b_cv, abl_b_m = fit_ablation_ridge(struct_num_cols, struct_cat_cols, "township_name")
    abl_c_m = compute_iaao_and_accuracy_metrics(y_test, pred_out["pred_log_ridge"].to_numpy(), ridge_duan)

    total_drop = abl_a_m["test_log_rmse"] - abl_c_m["test_log_rmse"]
    struct_drop = abl_a_m["test_log_rmse"] - abl_b_m["test_log_rmse"]
    spatial_drop = abl_b_m["test_log_rmse"] - abl_c_m["test_log_rmse"]

    abl_rows = [
        {
            "Ablation Specification": "A. Ridge + Core (7 Num + Township)",
            "Best Alpha": f"{abl_a_alpha:g}",
            "CV Log-RMSE": f"{abl_a_cv:.4f}",
            "Test Log-RMSE": f"{abl_a_m['test_log_rmse']:.4f}",
            "Test Log-R2": f"{abl_a_m['test_r2']:.4f}",
            "MdAPE (%)": f"{abl_a_m['mdape_pct']:.2f}%",
            "Dollar MAE": f"${abl_a_m['dollar_mae']:,.0f}",
            "Step Drop Share": "Baseline",
        },
        {
            "Ablation Specification": "B. Ridge + Rich Structural + Township",
            "Best Alpha": f"{abl_b_alpha:g}",
            "CV Log-RMSE": f"{abl_b_cv:.4f}",
            "Test Log-RMSE": f"{abl_b_m['test_log_rmse']:.4f}",
            "Test Log-R2": f"{abl_b_m['test_r2']:.4f}",
            "MdAPE (%)": f"{abl_b_m['mdape_pct']:.2f}%",
            "Dollar MAE": f"${abl_b_m['dollar_mae']:,.0f}",
            "Step Drop Share": f"{(struct_drop / total_drop) * 100:.1f}% (Structural)",
        },
        {
            "Ablation Specification": "C. Ridge + Rich Structural & Spatial (Full)",
            "Best Alpha": f"{best_alpha:g}",
            "CV Log-RMSE": f"{ridge_cv_rmse:.4f}",
            "Test Log-RMSE": f"{abl_c_m['test_log_rmse']:.4f}",
            "Test Log-R2": f"{abl_c_m['test_r2']:.4f}",
            "MdAPE (%)": f"{abl_c_m['mdape_pct']:.2f}%",
            "Dollar MAE": f"${abl_c_m['dollar_mae']:,.0f}",
            "Step Drop Share": f"{(spatial_drop / total_drop) * 100:.1f}% (Spatial)",
        },
    ]
    tbl4 = pd.DataFrame(abl_rows)
    tbl4.to_csv(os.path.join(TBL_DIR, "table4_ablation_ridge.csv"), index=False)
    print(tbl4.to_string(index=False))

    # -----------------------------------------------------------------------
    # Unseen-PIN vs. Repeat-PIN 2025 Subgroup Evaluation
    # -----------------------------------------------------------------------
    print("\n--- 2025 Unseen-PIN vs. Repeat-PIN Subgroup Check ---")
    train_pins = set(train_df["pin"].unique())
    seen_mask = pred_out["pin"].isin(train_pins)
    n_seen = int(seen_mask.sum())
    n_unseen = int((~seen_mask).sum())
    n_unique_overlap = int(pred_out.loc[seen_mask, "pin"].nunique())
    print(f"2025 Test: {len(pred_out):,} sales | Unseen PINs: {n_unseen:,} | Repeat PINs: {n_seen:,} ({n_unique_overlap:,} unique PINs)")

    unseen_rows = []
    sub_unseen = pred_out.loc[~seen_mask].reset_index(drop=True)
    y_unseen = sub_unseen["log_sale_price"].to_numpy(dtype=float)
    for label, slug, _ in eval_specs:
        duan = fitted_artifacts[slug]["duan"]
        m_u = compute_iaao_and_accuracy_metrics(y_unseen, sub_unseen[f"pred_log_{slug}"].to_numpy(), duan)
        unseen_rows.append({
            "Model": label,
            "Unseen N": f"{n_unseen:,}",
            "Unseen Log-RMSE": f"{m_u['test_log_rmse']:.4f}",
            "Unseen Log-R2": f"{m_u['test_r2']:.4f}",
            "Unseen MdAPE (%)": f"{m_u['mdape_pct']:.2f}%",
            "Unseen Dollar MAE": f"${m_u['dollar_mae']:,.0f}",
            "Unseen COD (%)": f"{m_u['cod_pct']:.2f}%",
            "Unseen PRD": f"{m_u['prd']:.3f}",
            "Unseen PRB": f"{m_u['prb']:+.3f}",
        })
    tbl5 = pd.DataFrame(unseen_rows)
    tbl5.to_csv(os.path.join(TBL_DIR, "table5_unseen_pins_2025.csv"), index=False)
    print(tbl5.to_string(index=False))

    # -----------------------------------------------------------------------
    # Paired Bootstrap 95% CIs (HistGradientBoosting - Ridge, 2025 Test Set)
    # -----------------------------------------------------------------------
    print("\n--- Paired Bootstrap 95% CIs: HistGradientBoosting minus Ridge (1,000 draws) ---")
    rng = np.random.default_rng(RANDOM_STATE)
    n_te = len(pred_out)
    yl_r = pred_out["pred_log_ridge"].to_numpy()
    yl_h = pred_out["pred_log_hist_gbr"].to_numpy()
    m_r_full = compute_iaao_and_accuracy_metrics(y_test, yl_r, ridge_duan)
    m_h_full = compute_iaao_and_accuracy_metrics(y_test, yl_h, hgb_duan)

    boot_metrics = ["test_log_rmse", "dollar_mae", "mdape_pct", "cod_pct", "prd", "prb"]
    boot_diffs: dict[str, list[float]] = {k: [] for k in boot_metrics}
    for _ in range(1000):
        idx = rng.integers(0, n_te, size=n_te)
        mr_b = compute_iaao_and_accuracy_metrics(y_test[idx], yl_r[idx], ridge_duan)
        mh_b = compute_iaao_and_accuracy_metrics(y_test[idx], yl_h[idx], hgb_duan)
        for k in boot_metrics:
            boot_diffs[k].append(mh_b[k] - mr_b[k])

    boot_rows = []
    for k in boot_metrics:
        point_diff = m_h_full[k] - m_r_full[k]
        lo, hi = np.percentile(boot_diffs[k], [2.5, 97.5])
        boot_rows.append({
            "metric": k,
            "hgb_value": float(m_h_full[k]),
            "ridge_value": float(m_r_full[k]),
            "diff_hgb_minus_ridge": float(point_diff),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(os.path.join(PROC_DIR, "bootstrap_hgb_vs_ridge_2025.csv"), index=False)
    print(boot_df.round(4).to_string(index=False))

    joblib_path = os.path.join(PROC_DIR, "fitted_models.joblib")
    joblib.dump(fitted_artifacts, joblib_path, compress=3)
    print(f"\nSaved fitted pipelines -> {joblib_path}")


if __name__ == "__main__":
    main()
