"""
pipeline_utils.py

Shared leak-free preprocessing transformers, feature specifications, and IAAO
valuation accuracy/equity metrics for Blog Post 10.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


CORE_NUM_COLS = [
    "log_bldg_sf", "log_land_sf", "house_age", "char_beds",
    "total_baths", "sale_month_sin", "sale_month_cos",
]
CORE_CAT_COLS = ["township_name"]

FULL_NUM_COLS = [
    "log_bldg_sf", "log_land_sf", "char_bldg_sf", "char_land_sf",
    "house_age", "char_beds", "char_rooms", "total_baths", "char_frpl",
    "sf_per_room", "bldg_to_land_ratio",
    "lat", "lon", "dist_loop_km", "dist_lake_km",
    "access_cmap_walk_total_score", "env_flood_fs_factor", "env_airport_noise_dnl",
    "sale_month_sin", "sale_month_cos",
]
FULL_CAT_COLS = [
    "township_name", "chicago_community_area_name", "nbhd",
    "school_elementary_district_name", "class", "char_type_resd",
    "char_ext_wall", "char_bsmt", "char_bsmt_fin", "char_heat",
    "char_air", "char_gar1_size", "char_repair_cnd", "char_cnst_qlty",
    "char_attic_fnsh", "char_porch",
]

FEATURE_LABELS = {
    "log_bldg_sf": "Log Building SqFt",
    "log_land_sf": "Log Lot SqFt",
    "char_bldg_sf": "Building SqFt",
    "char_land_sf": "Lot SqFt",
    "house_age": "House Age (Years)",
    "char_beds": "Bedrooms",
    "char_rooms": "Total Rooms",
    "total_baths": "Total Bathrooms",
    "char_frpl": "Fireplaces",
    "sf_per_room": "SqFt per Room",
    "bldg_to_land_ratio": "Building-to-Lot Ratio",
    "lat": "Latitude (North-South)",
    "lon": "Longitude (East-West)",
    "dist_loop_km": "Distance to The Loop (km)",
    "dist_lake_km": "Distance to Lakefront (km)",
    "access_cmap_walk_total_score": "CMAP Walkability Score",
    "env_flood_fs_factor": "Flood Risk Factor",
    "env_airport_noise_dnl": "Airport Noise (DNL)",
    "sale_month_sin": "Sale Seasonality (sin)",
    "sale_month_cos": "Sale Seasonality (cos)",
    "township_name": "Township",
    "chicago_community_area_name": "Community Area (76)",
    "nbhd": "Assessor Neighborhood",
    "school_elementary_district_name": "Elementary School District",
    "class": "Property Class Code",
    "char_type_resd": "Residence Type / Stories",
    "char_ext_wall": "Exterior Wall Material",
    "char_bsmt": "Basement Type",
    "char_bsmt_fin": "Basement Finish",
    "char_heat": "Heating System",
    "char_air": "Central Air Conditioning",
    "char_gar1_size": "Garage Capacity",
    "char_repair_cnd": "Exterior Repair Condition",
    "char_cnst_qlty": "Construction Quality",
    "char_attic_fnsh": "Attic Finish",
    "char_porch": "Porch Type",
}


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """
    Leak-free grouped median imputer for tabular DataFrames.
    Computes group-level medians (grouped by `group_col`) and global fallback
    medians solely on the training fold during `fit`, then applies them in `transform`.
    """

    def __init__(self, group_col: str, num_cols: list[str]):
        self.group_col = group_col
        self.num_cols = num_cols

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GroupMedianImputer requires a pandas DataFrame input.")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        work = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
        groups = X[self.group_col].fillna("Missing").astype(str)
        self.global_medians_ = work.median(axis=0).fillna(0.0).to_dict()
        grp_med = work.groupby(groups).median()
        self.group_medians_ = {
            col: grp_med[col].dropna().to_dict()
            for col in self.num_cols
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GroupMedianImputer requires a pandas DataFrame input.")
        out = X.copy()
        groups = out[self.group_col].fillna("Missing").astype(str)
        for col in self.num_cols:
            vals = pd.to_numeric(out[col], errors="coerce").astype(float)
            missing_mask = vals.isna()
            if missing_mask.any():
                mapped = groups.loc[missing_mask].map(self.group_medians_.get(col, {}))
                vals.loc[missing_mask] = mapped.fillna(self.global_medians_[col]).to_numpy()
            out[col] = vals
        return out


def prepare_feature_frame(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Returns a clean copy of df[num_cols + cat_cols] with consistent dtypes."""
    cols = list(dict.fromkeys(num_cols + cat_cols))
    out = df[cols].copy()
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in cat_cols:
        out[c] = (
            out[c]
            .fillna("Missing")
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )
        out.loc[out[c].isin(["", "nan", "None", "NaN"]), c] = "Missing"
    return out


def compute_iaao_and_accuracy_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    duan_smearing: float,
) -> dict[str, float]:
    """
    Computes standard out-of-sample log-scale accuracy and dollar-scale IAAO
    horizontal/vertical valuation equity metrics:
      - COD: Coefficient of Dispersion (%)
      - PRD: Price-Related Differential
      - PRB: IAAO Price-Related Bias slope
    """
    p_true = np.exp(y_true_log)
    p_pred = duan_smearing * np.exp(y_pred_log)

    log_rmse = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    log_mae = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log))

    dollar_mae = float(np.mean(np.abs(p_pred - p_true)))
    dollar_rmse = float(np.sqrt(np.mean((p_pred - p_true) ** 2)))
    ape = np.abs(p_pred - p_true) / p_true
    mdape_pct = float(np.median(ape) * 100.0)

    ratios = p_pred / p_true
    med_ratio = float(np.median(ratios))
    cod_pct = float(100.0 * np.mean(np.abs(ratios - med_ratio)) / med_ratio)
    prd = float(np.mean(ratios) / (np.sum(p_pred) / np.sum(p_true)))

    # IAAO Price-Related Bias (PRB): regresses normalized ratio deviation on log2 value proxy
    val_proxy = 0.5 * (p_true + p_pred / med_ratio)
    x_prb = np.log2(np.maximum(val_proxy, 1.0))
    y_prb = (ratios - med_ratio) / med_ratio
    x_centered = x_prb - np.mean(x_prb)
    prb = float(np.sum(x_centered * (y_prb - np.mean(y_prb))) / np.sum(x_centered ** 2))

    return {
        "test_log_rmse": log_rmse,
        "test_log_mae": log_mae,
        "test_r2": r2_log,
        "dollar_mae": dollar_mae,
        "dollar_rmse": dollar_rmse,
        "mdape_pct": mdape_pct,
        "median_ratio": med_ratio,
        "cod_pct": cod_pct,
        "prd": prd,
        "prb": prb,
    }
