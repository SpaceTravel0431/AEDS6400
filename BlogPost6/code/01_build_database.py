#!/usr/bin/env python3
"""
01_build_database.py
Ingest PSID extract (J366413.csv) into a normalized SQLite database.
Creates relational tables:
  1. `individuals`: Primary personal info (ID68, sex, birth year, father ID, mother ID)
  2. `annual_income`: Longitudinal income observations across survey waves
  3. `psid_raw`: Full unmanipulated extract for direct SQL tutorial demonstrations
"""

import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "J366413.csv"
DB_PATH = DATA_DIR / "psid_intergen.db"

def main():
    print(f"Reading raw CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df):,} records and {len(df.columns)} columns.")

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. Store raw table for tutorial self-joins
    df.to_sql("psid_raw", conn, index=False)
    cur.execute("CREATE INDEX idx_raw_self ON psid_raw (ER30001, ER30002)")
    cur.execute("CREATE INDEX idx_raw_father ON psid_raw (ER32016, ER32017)")

    # 2. Build cleaned normalized individuals table
    individuals = pd.DataFrame({
        "person_id": df["ER30001"] * 1000 + df["ER30002"],
        "fid1968": df["ER30001"],
        "pn": df["ER30002"],
        "sex": df["ER32000"].map({1: "Male", 2: "Female"}),
        "father_fid1968": df["ER32016"],
        "father_pn": df["ER32017"],
        "father_id": np.where(
            (df["ER32016"] > 0) & (df["ER32017"] > 0),
            df["ER32016"] * 1000 + df["ER32017"],
            np.nan
        ),
        "father_birth_year": np.where(df["ER32018"].between(1850, 2020), df["ER32018"], np.nan),
        "mother_fid1968": df["ER32009"],
        "mother_pn": df["ER32010"],
        "mother_id": np.where(
            (df["ER32009"] > 0) & (df["ER32010"] > 0),
            df["ER32009"] * 1000 + df["ER32010"],
            np.nan
        )
    })
    individuals.to_sql("individuals", conn, index=False)
    cur.execute("CREATE UNIQUE INDEX idx_ind_pid ON individuals (person_id)")
    cur.execute("CREATE INDEX idx_ind_father ON individuals (father_id)")

    # 3. Build Long-format Annual Income Table
    wave_mappings = [
        (1980, 1979, "V7412", None, "ER30315"),
        (1981, 1980, "V8065", None, "ER30345"),
        (1982, 1981, "V8689", None, "ER30375"),
        (1983, 1982, "V9375", None, "ER30401"),
        (1984, 1983, "V11022", None, "ER30431"),
        (2015, 2014, "ER65349", None, "ER34303"),
        (2017, 2016, "ER71426", "ER34504", "ER34503"),
        (2019, 2018, "ER77448", "ER34704", "ER34703"),
    ]

    income_records = []
    pids = df["ER30001"] * 1000 + df["ER30002"]

    for s_yr, inc_yr, inc_col, age_col, rel_col in wave_mappings:
        inc_val = df[inc_col].copy()
        inc_val = inc_val.replace([9999999, 999999, 99999999], np.nan)
        inc_val = np.where(inc_val > 0, inc_val, np.nan)

        age_val = df[age_col] if (age_col and age_col in df) else np.nan
        rel_val = df[rel_col] if (rel_col and rel_col in df) else np.nan

        temp = pd.DataFrame({
            "person_id": pids,
            "survey_year": s_yr,
            "income_year": inc_yr,
            "family_income": inc_val,
            "age": age_val,
            "relationship_to_head": rel_val
        })
        temp = temp.dropna(subset=["family_income"])
        income_records.append(temp)

    annual_income = pd.concat(income_records, ignore_index=True)
    annual_income.to_sql("annual_income", conn, index=False)
    cur.execute("CREATE INDEX idx_inc_pid_yr ON annual_income (person_id, income_year)")

    conn.commit()

    n_ind = cur.execute("SELECT COUNT(*) FROM individuals").fetchone()[0]
    n_inc = cur.execute("SELECT COUNT(*) FROM annual_income").fetchone()[0]
    n_matches = cur.execute("""
        SELECT COUNT(*)
        FROM individuals c
        JOIN individuals f ON c.father_id = f.person_id
    """).fetchone()[0]

    print("\n--- Database Build Complete ---")
    print(f"Total individuals: {n_ind:,}")
    print(f"Total positive annual income records: {n_inc:,}")
    print(f"Matched child-father pairs: {n_matches:,}")

    conn.close()

if __name__ == "__main__":
    main()
