#!/usr/bin/env python3
"""
02_sql_queries.py
Executes and validates the core SQL queries required by Blog Post 6:
  - SELECT, WHERE, aliases, and filtering
  - INNER JOIN / SELF-JOIN on composite keys (fid1968, pn)
  - GROUP BY and aggregate functions (AVG, COUNT, MIN, MAX)
  - Multi-year averaging vs single-year snapshots
"""

import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "psid_intergen.db"

def main():
    conn = sqlite3.connect(DB_PATH)

    print("==================================================")
    print("Query 1: Direct SQL Self-Join on Raw Identifiers")
    print("==================================================")
    q1 = """
    SELECT 
        c.ER30001 AS child_fid1968,
        c.ER30002 AS child_pn,
        c.ER32000 AS child_sex,
        f.ER30001 AS father_fid1968,
        f.ER30002 AS father_pn,
        c.ER71426 AS child_income_2016,
        f.V7412 AS father_income_1979
    FROM psid_raw AS c
    INNER JOIN psid_raw AS f
        ON c.ER32016 = f.ER30001
       AND c.ER32017 = f.ER30002
    WHERE c.ER32016 > 0 
      AND c.ER32017 > 0
      AND c.ER71426 > 0 AND c.ER71426 < 9999999
      AND f.V7412 > 0   AND f.V7412 < 9999999
    LIMIT 5;
    """
    df1 = pd.read_sql_query(q1, conn)
    print(df1)

    print("\n==================================================")
    print("Query 2: Multi-Year Averaged Income with GROUP BY & AVG")
    print("==================================================")
    q2 = """
    SELECT 
        person_id,
        COUNT(income_year) AS years_observed,
        ROUND(AVG(family_income), 2) AS permanent_income,
        MIN(family_income) AS min_income,
        MAX(family_income) AS max_income
    FROM annual_income
    WHERE income_year BETWEEN 1979 AND 1983
    GROUP BY person_id
    HAVING COUNT(income_year) >= 3
    ORDER BY years_observed DESC, permanent_income DESC
    LIMIT 5;
    """
    df2 = pd.read_sql_query(q2, conn)
    print(df2)

    print("\n==================================================")
    print("Query 3: Full Intergenerational Matched Analysis Dataset")
    print("==================================================")
    q3 = """
    WITH father_avg AS (
        SELECT 
            person_id AS father_id,
            COUNT(income_year) AS father_years_obs,
            AVG(family_income) AS father_income_avg,
            MAX(CASE WHEN income_year = 1979 THEN family_income END) AS father_income_1979
        FROM annual_income
        WHERE income_year BETWEEN 1979 AND 1983
        GROUP BY person_id
        HAVING COUNT(income_year) >= 3
    ),
    child_avg AS (
        SELECT 
            person_id AS child_id,
            COUNT(income_year) AS child_years_obs,
            AVG(family_income) AS child_income_avg,
            MAX(CASE WHEN income_year = 2016 THEN family_income END) AS child_income_2016,
            MAX(CASE WHEN income_year = 2016 THEN age END) AS child_age_2017
        FROM annual_income
        WHERE income_year IN (2014, 2016, 2018)
        GROUP BY person_id
        HAVING COUNT(income_year) >= 1
    )
    SELECT 
        c.person_id AS child_id,
        c.sex AS child_sex,
        ca.child_age_2017,
        ca.child_income_2016,
        ca.child_income_avg,
        ca.child_years_obs,
        f.person_id AS father_id,
        fa.father_income_1979,
        fa.father_income_avg,
        fa.father_years_obs
    FROM individuals AS c
    INNER JOIN father_avg AS fa
        ON c.father_id = fa.father_id
    INNER JOIN child_avg AS ca
        ON c.person_id = ca.child_id
    INNER JOIN individuals AS f
        ON c.father_id = f.person_id
    WHERE ca.child_income_2016 > 0 
      AND fa.father_income_1979 > 0
      AND ca.child_age_2017 BETWEEN 25 AND 55;
    """
    df3 = pd.read_sql_query(q3, conn)
    print(f"Constructed matched sample size: {len(df3):,} parent-child pairs.")
    print("Sample preview:")
    print(df3.head())

    conn.close()

if __name__ == "__main__":
    main()
