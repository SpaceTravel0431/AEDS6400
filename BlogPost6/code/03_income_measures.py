#!/usr/bin/env python3
"""Step 2 — measure parental and child income (single year vs multi-year).

Sample (v4, relaxed):
  parent  : at least 3 of the five 1980-84 waves with positive family income
  child   : observed in 2015 (single-year measure) with own-family income,
            aged 25-55 in 2015; additional 2017/2019 waves are used for the
            multi-year average when available

Outputs
-------
results/tables/analysis_sample.csv
results/tables/descriptive_statistics.csv
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "psid_intergen.db"
TABLES = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

MIN_PARENT_YEARS = 3
AGE_MIN, AGE_MAX = 25, 55

SAMPLE_SQL = f"""
WITH parent_income AS (
    SELECT person_id,
           COUNT(*)                          AS parent_years,
           AVG(family_income)                AS parent_mean_income,
           MAX(CASE WHEN survey_year = 1980
                    THEN family_income END)   AS parent_income_1980
    FROM annual_income
    WHERE survey_year BETWEEN 1980 AND 1984
      AND family_income > 0
    GROUP BY person_id
    HAVING COUNT(*) >= {MIN_PARENT_YEARS}
),
child_income AS (
    SELECT person_id,
           COUNT(*)                          AS child_waves,
           AVG(family_income)                AS child_mean_income,
           MAX(CASE WHEN survey_year = 2015
                    THEN family_income END)   AS child_income_2015,
           MAX(CASE WHEN survey_year = 2015
                    THEN age END)             AS age_2015
    FROM annual_income
    WHERE survey_year BETWEEN 2015 AND 2019
      AND family_income > 0
      AND is_own_family = 1
    GROUP BY person_id
),
father_1980 AS (
    SELECT person_id, relationship_to_head AS father_rel_1980
    FROM annual_income WHERE survey_year = 1980
),
child_2015 AS (
    SELECT person_id,
           sequence_number       AS child_seq_2015,
           relationship_to_head  AS child_rel_2015
    FROM annual_income WHERE survey_year = 2015
)
SELECT pc.child_id,
       pc.parent_id,
       p.parent_years,
       p.parent_mean_income,
       p.parent_income_1980,
       c.child_waves,
       c.child_mean_income,
       c.child_income_2015,
       c.age_2015,
       i.sex                AS child_sex,
       i.father_birth_year,
       f.father_rel_1980,
       c15.child_seq_2015,
       c15.child_rel_2015
FROM parent_child AS pc
JOIN parent_income AS p  ON p.person_id = pc.parent_id
JOIN child_income  AS c  ON c.person_id = pc.child_id
JOIN individuals   AS i  ON i.person_id = pc.child_id
LEFT JOIN father_1980 AS f ON f.person_id = pc.parent_id
LEFT JOIN child_2015  AS c15 ON c15.person_id = pc.child_id
WHERE pc.relation = 'father';
"""

con = sqlite3.connect(DB)
df = pd.read_sql_query(SAMPLE_SQL, con)
df = df[df["child_income_2015"].notna()
        & df["parent_income_1980"].notna()
        & df["age_2015"].between(AGE_MIN, AGE_MAX)].copy()

for col in ["parent_mean_income", "parent_income_1980", "child_mean_income", "child_income_2015"]:
    df[f"log_{col}"] = np.log(df[col])

df.to_csv(TABLES / "analysis_sample.csv", index=False)

def describe(s: pd.Series) -> dict:
    return {"n": int(s.notna().sum()), "mean": float(s.mean()),
            "median": float(s.median()), "p10": float(s.quantile(0.10)),
            "p90": float(s.quantile(0.90))}

rows = []
for name, col in [
    ("parent income, 1980 only", "parent_income_1980"),
    ("parent income, 1980-84 mean", "parent_mean_income"),
    ("child income, 2015 only", "child_income_2015"),
    ("child income, 2015-19 mean", "child_mean_income"),
    ("child age in 2015", "age_2015"),
]:
    rows.append({"measure": name, **describe(df[col])})
pd.DataFrame(rows).to_csv(TABLES / "descriptive_statistics.csv", index=False)

print(f"analysis sample: {len(df):,} father-child pairs")
print(f"distinct fathers: {df.parent_id.nunique():,}")
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.1f}"))
