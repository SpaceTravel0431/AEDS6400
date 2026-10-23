#!/usr/bin/env python3
"""Step 1 — match parents and children with SQL.

Teaches: SELECT, JOIN (self-join through the parent_child view), GROUP BY/HAVING.
Outputs: results/tables/matched_parent_child.csv, results/tables/match_diagnostics.csv
"""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "psid_intergen.db"
TABLES = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

con = sqlite3.connect(DB)

# 1. All parent-child links, built from the two parent-pointer columns.
pairs = pd.read_sql_query("""
    SELECT child_id, parent_id, relation
    FROM parent_child
    ORDER BY child_id, relation;
""", con)

# 2. A child must not have two fathers (or two mothers) in the same relation.
dups = pd.read_sql_query("""
    SELECT child_id, relation, COUNT(*) AS n
    FROM parent_child
    GROUP BY child_id, relation
    HAVING COUNT(*) > 1;
""", con)
assert dups.empty, f"duplicate parent links:\n{dups.head()}"

# 3. Coverage by relation.
coverage = pd.read_sql_query("""
    SELECT relation,
           COUNT(*) AS n_children,
           COUNT(DISTINCT parent_id) AS n_parents
    FROM parent_child
    GROUP BY relation
    ORDER BY relation;
""", con)

pairs.to_csv(TABLES / "matched_parent_child.csv", index=False)
coverage.to_csv(TABLES / "match_diagnostics.csv", index=False)

print("parent-child links")
print(coverage.to_string(index=False))
print(f"\ntotal links: {len(pairs):,}")
print(f"duplicate links: {len(dups)}")
print(f"saved: {TABLES/'matched_parent_child.csv'}")
