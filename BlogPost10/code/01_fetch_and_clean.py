#!/usr/bin/env python3
"""
01_fetch_and_clean.py

Programmatically acquires 2023–2025 City of Chicago residential single-family
property transactions and structural/spatial attributes via the Cook County
Assessor's Open Data Socrata API (anonymous access, no App Token required):

  1. Assessor - Parcel Sales (wvhk-k5uv)
  2. Assessor - Single and Multi-Family Improvement Characteristics (x54s-btds)
  3. Assessor - Parcel Universe (nj4t-kc8j)

Joins records by zero-padded 14-digit PIN and sale year, filters to clean
arm's-length residential sales, engineers deterministic physical/spatial
features (strictly excluding any assessor market/tax value columns to prevent
target leakage), caches raw API snapshots in data/raw/, and saves the clean
modeling dataset and sample summary table.
"""

from __future__ import annotations

import argparse
import io
import os
import time
from typing import Iterable

import numpy as np
import pandas as pd
import requests


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TBL_DIR = os.path.join(BASE_DIR, "results", "tables")

SOCRATA_BASE = "https://datacatalog.cookcountyil.gov/resource"
DATASET_SALES = "wvhk-k5uv"
DATASET_CHARS = "x54s-btds"
DATASET_UNIVERSE = "nj4t-kc8j"

CHICAGO_TOWNSHIPS = ("70", "71", "72", "73", "74", "75", "76", "77")
SF_CLASSES = (
    "202", "203", "204", "205", "206", "207",
    "208", "209", "210", "234", "278", "295",
)
YEARS = (2023, 2024, 2025)

# Lake Michigan shoreline polyline along Chicago (lat, lon) from Rogers Park to South Chicago
LAKEFRONT_POINTS = np.array([
    [42.023, -87.665],
    [41.998, -87.656],
    [41.969, -87.646],
    [41.944, -87.638],
    [41.921, -87.630],
    [41.898, -87.619],
    [41.882, -87.613],
    [41.855, -87.608],
    [41.825, -87.601],
    [41.795, -87.580],
    [41.760, -87.562],
    [41.720, -87.528],
])
THE_LOOP_COORDS = (41.8781, -87.6298)


def _in_clause(values: Iterable[str]) -> str:
    return "(" + ",".join(f"'{v}'" for v in values) + ")"


def normalize_pin(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(14)
    )


def normalize_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "AEDS6400-Chicago-Housing/1.0"})
    return session


def fetch_csv_with_retry(
    session: requests.Session,
    dataset_id: str,
    select_cols: list[str],
    where_clause: str,
    limit: int = 50000,
    order_by: str = "row_id",
    dtype: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Fetches all matching rows from a Socrata CSV endpoint with pagination & TLS/rate-limit retries."""
    url = f"{SOCRATA_BASE}/{dataset_id}.csv"
    backoff_schedule = [2, 4, 8, 12, 16, 20]
    frames: list[pd.DataFrame] = []
    offset = 0

    while True:
        params = {
            "$select": ",".join(select_cols),
            "$where": where_clause,
            "$order": order_by,
            "$limit": str(limit),
            "$offset": str(offset),
        }
        resp_text = None
        for attempt, wait_sec in enumerate(backoff_schedule, start=1):
            try:
                resp = session.get(url, params=params, timeout=60)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                resp_text = resp.text
                break
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.HTTPError,
            ) as exc:
                if attempt == len(backoff_schedule):
                    raise RuntimeError(
                        f"Failed fetching {dataset_id} (offset={offset}) after {attempt} attempts: {exc}"
                    ) from exc
                print(f"  [retry {attempt}/{len(backoff_schedule)}] {dataset_id} offset={offset}: {exc}")
                time.sleep(wait_sec)

        assert resp_text is not None
        if not resp_text.strip():
            break
        chunk = pd.read_csv(io.StringIO(resp_text), dtype=dtype, low_memory=False)
        if chunk.empty:
            break
        frames.append(chunk)
        if len(chunk) < limit:
            break
        offset += limit
        time.sleep(0.35)

    if not frames:
        return pd.DataFrame(columns=select_cols)
    return pd.concat(frames, ignore_index=True)


def fetch_sales(session: requests.Session) -> pd.DataFrame:
    select_cols = [
        "pin", "year", "township_code", "nbhd", "class", "sale_date",
        "sale_price", "doc_no", "deed_type", "is_multisale",
        "num_parcels_sale", "sale_type",
    ]
    where_clause = (
        f"year IN {_in_clause([str(y) for y in YEARS])} "
        f"AND township_code IN {_in_clause(CHICAGO_TOWNSHIPS)} "
        f"AND class IN {_in_clause(SF_CLASSES)} "
        "AND is_multisale=false "
        "AND sale_filter_same_sale_within_365=false "
        "AND sale_filter_less_than_10k=false "
        "AND sale_filter_deed_type=false"
    )
    dtype = {
        "pin": str, "year": str, "township_code": str,
        "nbhd": str, "class": str, "doc_no": str,
    }
    print("Fetching Parcel Sales (wvhk-k5uv)...")
    df = fetch_csv_with_retry(
        session, DATASET_SALES, select_cols, where_clause, limit=50000, order_by="row_id", dtype=dtype
    )
    df["pin"] = normalize_pin(df["pin"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["township_code"] = normalize_code(df["township_code"])
    df["nbhd"] = normalize_code(df["nbhd"])
    df["class"] = normalize_code(df["class"])
    print(f"  Retrieved {len(df):,} raw sales rows.")
    return df


def fetch_chars(session: requests.Session, sold_keys: set[tuple[str, int]]) -> pd.DataFrame:
    select_cols = [
        "pin", "year", "card", "class", "township_code",
        "char_yrblt", "char_bldg_sf", "char_land_sf", "char_beds", "char_rooms",
        "char_fbath", "char_hbath", "char_frpl", "char_type_resd", "char_cnst_qlty",
        "char_attic_fnsh", "char_gar1_att", "char_gar1_size", "char_bsmt",
        "char_ext_wall", "char_heat", "char_repair_cnd", "char_bsmt_fin",
        "char_porch", "char_air",
    ]
    dtype = {"pin": str, "year": str, "card": str, "class": str, "township_code": str}
    matched_chunks: list[pd.DataFrame] = []
    print("Fetching Improvement Characteristics (x54s-btds) by year & township...")

    for yr in YEARS:
        yr_clause = f"year IN ('{yr}','{yr}.0')"
        for twp in CHICAGO_TOWNSHIPS:
            where_clause = (
                f"{yr_clause} AND township_code='{twp}' "
                "AND card IN ('1','1.0') AND pin_is_multicard=false "
                f"AND class IN {_in_clause(SF_CLASSES)}"
            )
            chunk = fetch_csv_with_retry(
                session, DATASET_CHARS, select_cols, where_clause, limit=60000, order_by="row_id", dtype=dtype
            )
            if chunk.empty:
                continue
            chunk["pin"] = normalize_pin(chunk["pin"])
            chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").astype("Int64")
            chunk["township_code"] = normalize_code(chunk["township_code"])
            chunk["class"] = normalize_code(chunk["class"])
            mask = [
                (p, int(y)) in sold_keys
                for p, y in zip(chunk["pin"], chunk["year"].fillna(-1))
            ]
            matched = chunk.loc[mask].copy()
            matched_chunks.append(matched)
            time.sleep(0.25)
        print(f"  Completed year {yr} characteristics.")

    df = pd.concat(matched_chunks, ignore_index=True) if matched_chunks else pd.DataFrame(columns=select_cols)
    print(f"  Retained {len(df):,} matched improvement characteristic rows for sold (PIN, year) pairs.")
    return df


def fetch_universe(session: requests.Session, sold_keys: set[tuple[str, int]]) -> pd.DataFrame:
    select_cols = [
        "pin", "year", "township_name", "township_code", "nbhd_code", "zip_code",
        "lon", "lat", "chicago_community_area_name", "env_flood_fema_sfha",
        "env_flood_fs_factor", "env_airport_noise_dnl",
        "access_cmap_walk_total_score", "school_elementary_district_name",
    ]
    dtype = {"pin": str, "year": str, "township_code": str, "nbhd_code": str, "zip_code": str}
    matched_chunks: list[pd.DataFrame] = []
    print("Fetching Parcel Universe (nj4t-kc8j) strictly by sale year & township...")

    for yr in YEARS:
        yr_clause = f"year IN ('{yr}','{yr}.0')"
        yr_sold_pins = {p for (p, y) in sold_keys if y == yr}
        yr_chunks: list[pd.DataFrame] = []

        for twp in CHICAGO_TOWNSHIPS:
            where_clause = (
                f"{yr_clause} AND township_code='{twp}' AND class IN {_in_clause(SF_CLASSES)}"
            )
            chunk = fetch_csv_with_retry(
                session, DATASET_UNIVERSE, select_cols, where_clause, limit=60000, order_by="row_id", dtype=dtype
            )
            if chunk.empty:
                continue
            chunk["pin"] = normalize_pin(chunk["pin"])
            chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce").astype("Int64")
            matched = chunk[chunk["pin"].isin(yr_sold_pins)].copy()
            yr_chunks.append(matched)
            time.sleep(0.25)

        df_yr = pd.concat(yr_chunks, ignore_index=True) if yr_chunks else pd.DataFrame(columns=select_cols)
        found_yr = set(df_yr["pin"].unique()) if not df_yr.empty else set()
        missing_yr = sorted(yr_sold_pins - found_yr)
        print(f"  Year {yr} universe: matched {len(found_yr):,} sold PINs; {len(missing_yr):,} missing class filter.")

        # Same-year-only fallback for parcels whose class changed or differed in nj4t-kc8j (never uses future years)
        if missing_yr:
            batch_size = 150
            fb_yr_chunks: list[pd.DataFrame] = []
            for i in range(0, len(missing_yr), batch_size):
                batch = missing_yr[i : i + batch_size]
                where_clause = f"{yr_clause} AND pin IN {_in_clause(batch)}"
                fb = fetch_csv_with_retry(
                    session, DATASET_UNIVERSE, select_cols, where_clause, limit=1000, order_by="row_id", dtype=dtype
                )
                if not fb.empty:
                    fb["pin"] = normalize_pin(fb["pin"])
                    fb["year"] = pd.to_numeric(fb["year"], errors="coerce").astype("Int64")
                    fb_yr_chunks.append(fb)
                time.sleep(0.25)
            if fb_yr_chunks:
                df_fb = pd.concat(fb_yr_chunks, ignore_index=True)
                print(f"    Same-year fallback recovered {df_fb['pin'].nunique():,} additional PINs for {yr}.")
                df_yr = pd.concat([df_yr, df_fb], ignore_index=True)

        matched_chunks.append(df_yr)

    combined = pd.concat(matched_chunks, ignore_index=True) if matched_chunks else pd.DataFrame(columns=select_cols)
    if combined.empty:
        return combined

    combined["year"] = pd.to_numeric(combined["year"], errors="coerce").astype("Int64")
    combined["township_code"] = normalize_code(combined["township_code"])
    combined["nbhd_code"] = normalize_code(combined["nbhd_code"])
    combined = (
        combined.sort_values(["pin", "year"])
        .drop_duplicates(subset=["pin", "year"], keep="first")
        .reset_index(drop=True)
    )
    print(f"  Final deduplicated Parcel Universe (PIN, year) rows: {len(combined):,}.")
    return combined


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def min_dist_to_lake_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    dists = np.column_stack([
        haversine_km(lat, lon, pt_lat, pt_lon)
        for pt_lat, pt_lon in LAKEFRONT_POINTS
    ])
    return dists.min(axis=1)


def load_or_fetch_raw(refresh_api: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sales_path = os.path.join(RAW_DIR, "ccao_sales_chicago_2023_2025.csv")
    chars_path = os.path.join(RAW_DIR, "ccao_chars_chicago_2023_2025.csv")
    univ_path = os.path.join(RAW_DIR, "ccao_universe_chicago_2023_2025.csv")

    if (
        not refresh_api
        and os.path.exists(sales_path)
        and os.path.exists(chars_path)
        and os.path.exists(univ_path)
    ):
        print("Reusing cached raw CSVs in data/raw/ (pass --refresh-api to re-download)...")
        sales = pd.read_csv(
            sales_path,
            dtype={"pin": str, "township_code": str, "nbhd": str, "class": str, "doc_no": str},
            low_memory=False,
        )
        chars = pd.read_csv(
            chars_path,
            dtype={"pin": str, "township_code": str, "class": str},
            low_memory=False,
        )
        univ = pd.read_csv(
            univ_path,
            dtype={"pin": str, "township_code": str, "nbhd_code": str, "zip_code": str},
            low_memory=False,
        )
        sales["pin"] = normalize_pin(sales["pin"])
        chars["pin"] = normalize_pin(chars["pin"])
        univ["pin"] = normalize_pin(univ["pin"])
        return sales, chars, univ

    session = create_session()
    sales = fetch_sales(session)
    sales.to_csv(sales_path, index=False)

    sold_keys = set(zip(sales["pin"], sales["year"].astype(int)))
    chars = fetch_chars(session, sold_keys)
    chars.to_csv(chars_path, index=False)

    univ = fetch_universe(session, sold_keys)
    univ.to_csv(univ_path, index=False)
    return sales, chars, univ


def clean_and_engineer(
    sales: pd.DataFrame, chars: pd.DataFrame, univ: pd.DataFrame
) -> pd.DataFrame:
    print("\n--- Cleaning & Merging Pipeline ---")
    n0 = len(sales)
    sales = sales.copy()
    sales["year"] = pd.to_numeric(sales["year"], errors="coerce").astype(int)
    sales["sale_price"] = pd.to_numeric(sales["sale_price"], errors="coerce")
    sales["sale_date_dt"] = pd.to_datetime(sales["sale_date"], errors="coerce")
    sales = sales.drop_duplicates(subset=["pin", "sale_date", "doc_no"]).reset_index(drop=True)
    print(f"Sales after exact (pin, sale_date, doc_no) dedup: {len(sales):,} (from {n0:,})")

    chars = chars.copy()
    chars["year"] = pd.to_numeric(chars["year"], errors="coerce").astype(int)
    chars["card_num"] = pd.to_numeric(chars["card"], errors="coerce")
    chars = chars[chars["card_num"] == 1].drop_duplicates(subset=["pin", "year"], keep="first")
    chars = chars.drop(columns=[c for c in ("card", "card_num", "class", "township_code") if c in chars.columns])

    univ = univ.copy()
    univ["year"] = pd.to_numeric(univ["year"], errors="coerce").astype(int)
    univ["univ_year"] = univ["year"]
    univ = univ.drop(columns=[c for c in ("township_code",) if c in univ.columns])
    univ = univ.drop_duplicates(subset=["pin", "year"], keep="first")

    merged = sales.merge(chars, on=["pin", "year"], how="inner", validate="many_to_one")
    n_after_chars = len(merged)
    print(f"After inner join with sale-year chars (pin, year): {n_after_chars:,} ({n_after_chars / len(sales):.1%})")

    merged = merged.merge(univ, on=["pin", "year"], how="inner", validate="many_to_one")
    assert (merged["year"] == merged["univ_year"]).all(), "Look-ahead bias detected in Parcel Universe merge!"
    merged = merged.drop(columns=["univ_year"])
    n_after_univ = len(merged)
    print(f"After inner join with sale-year Parcel Universe (pin, year): {n_after_univ:,} ({n_after_univ / len(sales):.1%})")

    num_to_cast = [
        "sale_price", "char_yrblt", "char_bldg_sf", "char_land_sf", "char_beds",
        "char_rooms", "char_fbath", "char_hbath", "char_frpl", "lon", "lat",
        "env_flood_fs_factor", "env_airport_noise_dnl", "access_cmap_walk_total_score",
    ]
    for col in num_to_cast:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    # Transparent economic & physical sanity bounds (strictly prior to modeling)
    valid_mask = (
        merged["sale_price"].between(25_000, 5_000_000)
        & merged["char_bldg_sf"].between(300, 15_000)
        & merged["char_land_sf"].between(400, 100_000)
        & (merged["char_yrblt"].isna() | merged["char_yrblt"].between(1850, 2025))
        & merged["lat"].between(41.60, 42.05)
        & merged["lon"].between(-87.95, -87.50)
        & merged["sale_date_dt"].notna()
    )
    clean = merged.loc[valid_mask].copy().reset_index(drop=True)
    print(f"After domain & coordinate bounds ($25k-$5M, valid SF/lat/lon): {len(clean):,}")

    # Deterministic physical & spatial features (no assessor values or target info)
    clean["log_sale_price"] = np.log(clean["sale_price"])
    clean["log_bldg_sf"] = np.log(clean["char_bldg_sf"])
    clean["log_land_sf"] = np.log(clean["char_land_sf"])
    clean["house_age"] = np.where(
        clean["char_yrblt"].notna(),
        np.clip(clean["year"] - clean["char_yrblt"], 0.0, None),
        np.nan,
    )
    clean["total_baths"] = clean["char_fbath"].fillna(0.0) + 0.5 * clean["char_hbath"].fillna(0.0)
    clean.loc[clean["char_fbath"].isna() & clean["char_hbath"].isna(), "total_baths"] = np.nan
    clean["sf_per_room"] = clean["char_bldg_sf"] / np.maximum(clean["char_rooms"].fillna(5.0), 1.0)
    clean["bldg_to_land_ratio"] = clean["char_bldg_sf"] / np.maximum(clean["char_land_sf"], 1.0)

    clean["sale_month"] = clean["sale_date_dt"].dt.month.astype(int)
    clean["sale_month_sin"] = np.sin(2.0 * np.pi * clean["sale_month"] / 12.0)
    clean["sale_month_cos"] = np.cos(2.0 * np.pi * clean["sale_month"] / 12.0)

    clean["dist_loop_km"] = haversine_km(
        clean["lat"].to_numpy(), clean["lon"].to_numpy(), *THE_LOOP_COORDS
    )
    clean["dist_lake_km"] = min_dist_to_lake_km(
        clean["lat"].to_numpy(), clean["lon"].to_numpy()
    )
    clean["north_side"] = (clean["lat"] >= 41.88).astype(int)

    # Normalize neighborhood fallback and categorical string columns
    clean["nbhd"] = clean["nbhd"].fillna(clean.get("nbhd_code")).astype(str)
    cat_cols = [
        "township_name", "chicago_community_area_name", "nbhd",
        "school_elementary_district_name", "class", "char_type_resd",
        "char_ext_wall", "char_bsmt", "char_bsmt_fin", "char_heat",
        "char_air", "char_gar1_size", "char_repair_cnd", "char_cnst_qlty",
        "char_attic_fnsh", "char_porch",
    ]
    for col in cat_cols:
        clean[col] = (
            clean[col]
            .fillna("Missing")
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )
        clean.loc[clean[col].isin(["", "nan", "None", "NaN"]), col] = "Missing"

    clean = clean.sort_values(["year", "sale_date_dt", "pin"]).reset_index(drop=True)
    return clean


def build_sample_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    splits = [
        ("Training Sample (2023–2024)", df[df["year"].isin([2023, 2024])]),
        ("Test Sample (2025)", df[df["year"] == 2025]),
        ("Full Clean Sample (2023–2025)", df),
    ]
    rows = []
    for label, sub in splits:
        q25, q75 = np.percentile(sub["sale_price"], [25, 75])
        rows.append({
            "Sample Split": label,
            "Sales (N)": f"{len(sub):,}",
            "Median Price": f"${sub['sale_price'].median():,.0f}",
            "Price IQR": f"${q25:,.0f} – ${q75:,.0f}",
            "Median Bldg SqFt": f"{sub['char_bldg_sf'].median():,.0f}",
            "Median Age (Yrs)": f"{sub['house_age'].median():.0f}",
            "Median Lake Dist (km)": f"{sub['dist_lake_km'].median():.2f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and clean Cook County Chicago SF housing data.")
    parser.add_argument(
        "--refresh-api", action="store_true",
        help="Re-download raw CSV snapshots from Cook County Socrata API instead of using data/raw/ cache.",
    )
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    os.makedirs(TBL_DIR, exist_ok=True)

    sales, chars, univ = load_or_fetch_raw(refresh_api=args.refresh_api)
    clean = clean_and_engineer(sales, chars, univ)

    out_path = os.path.join(PROC_DIR, "chicago_sf_sales_2023_2025.csv")
    clean.to_csv(out_path, index=False)

    tbl1 = build_sample_summary_table(clean)
    tbl1_path = os.path.join(TBL_DIR, "table1_sample_summary.csv")
    tbl1.to_csv(tbl1_path, index=False)

    print("\n--- Final Dataset Summary ---")
    print(clean.groupby("year")["sale_price"].agg(["count", "median", "mean"]).to_string())
    print("\nMissingness check (core modeling columns):")
    check_cols = ["log_sale_price", "lat", "lon", "char_bldg_sf", "house_age", "total_baths"]
    print(clean[check_cols].isna().sum().to_string())
    print("\nTable 1:")
    print(tbl1.to_string(index=False))
    print(f"\nSaved clean dataset -> {out_path}")
    print(f"Saved Table 1       -> {tbl1_path}")


if __name__ == "__main__":
    main()
