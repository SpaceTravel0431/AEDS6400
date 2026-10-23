#!/usr/bin/env python3
"""Build data/psid_intergen.db from PSID Data Center extract J366413.

Input
-----
data/J366413.xlsx         52 variables, 47,746 persons
data/J366413_labels.txt   variable code -> official label

Output
------
data/psid_intergen.db
    waves          survey year -> income year / source variables
    variables      variable code -> official label
    psid_raw       52 delivered columns, raw missing codes preserved
    individuals    one row per person + parent pointers + birth year
    annual_income  one row per person-wave (long format)
    parent_child   view: child_id, parent_id, relation

Semantics that matter
---------------------
1. `family_income` is FAMILY income. For a person still living with their
   parents it is the parents' income, not their own. `is_own_family` flags the
   rows where the person is the head/spouse/partner of the family unit, i.e.
   the rows that can be read as that person's own income.
2. Relationship codes changed in 1983: 1980-82 use 1=head, 2=wife, 9=husband;
   1983-2019 use 10=head, 20=spouse, 22=partner, 30=child.
3. A positive interview number alone does NOT mean the person was in that
   wave: later-born persons inherit the family's 1980 ID. Membership is
   signalled by a positive relationship code.
4. The workbook stores <sheetPr synchVertical="..."/>, which openpyxl rejects
   (it expects syncVertical); we rewrite that attribute in a temp copy.
"""
from __future__ import annotations

import re
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
XLSX = DATA / "J366413.xlsx"
LABELS = DATA / "J366413_labels.txt"
DB = DATA / "psid_intergen.db"

# survey, income_year, income_var, interview_var, seq_var, rel_var, age_var
WAVES = [
    (1980, 1979, "V7412",   "ER30313", "ER30314", "ER30315", None),
    (1981, 1980, "V8065",   "ER30343", "ER30344", "ER30345", None),
    (1982, 1981, "V8689",   "ER30373", "ER30374", "ER30375", None),
    (1983, 1982, "V9375",   "ER30399", "ER30400", "ER30401", None),
    (1984, 1983, "V11022",  "ER30429", "ER30430", "ER30431", None),
    (2015, 2014, "ER65349", "ER34301", "ER34302", "ER34303", None),
    (2017, 2016, "ER71426", "ER34501", "ER34502", "ER34503", "ER34504"),
    (2019, 2018, "ER77448", "ER34701", "ER34702", "ER34703", "ER34704"),
]

PARENT_MISSING = 999
YEAR_MISSING = {0, 9998, 9999}

# head / spouse / partner codes by era
OWN_FAMILY_CODES = {
    "early": {1, 2, 9},      # 1980-1982: head, wife, husband of head
    "late": {10, 20, 22},    # 1983-2019: head, spouse, partner
}


def read_extract(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        items = {name: z.read(name) for name in z.namelist()}
    sheet = "xl/worksheets/sheet1.xml"
    items[sheet] = items[sheet].replace(b"synchVertical", b"syncVertical")
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as z:
            for name, blob in items.items():
                z.writestr(name, blob)
        return pd.read_excel(tmp_path, sheet_name=0)
    finally:
        tmp_path.unlink(missing_ok=True)


def read_labels(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(\S+)\s{2,}(.+?)\s*$", line)
        if m and m.group(1) not in {"Variable", "******"}:
            rows.append({"code": m.group(1), "label": re.sub(r"\s+", " ", m.group(2))})
    return pd.DataFrame(rows)


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_income(s: pd.Series, survey_year: int) -> pd.Series:
    v = num(s).where(lambda x: x != 999999)   # top code
    v = v.where(lambda x: x != 0)             # 0 = Inap
    if survey_year <= 1984:
        v = v.where(lambda x: x > 0)          # pre-1994: no negative incomes
    return v


def clean_age(s: pd.Series) -> pd.Series:
    v = num(s)
    return v.where(v.between(1, 125))


def build() -> None:
    df = read_extract(XLSX)
    labels = read_labels(LABELS)
    assert set(labels.code) == set(df.columns), "labels and columns do not match"

    pid = (num(df["ER30001"]) * 1000 + num(df["ER30002"])).astype("int64")
    assert pid.is_unique

    def parent(fid_col: str, pn_col: str):
        fid = num(df[fid_col]).where(lambda s: (s > 0) & (s != PARENT_MISSING))
        pn = num(df[pn_col]).where(lambda s: s > 0)
        ident = (fid * 1000 + pn).where(fid.notna() & pn.notna())
        return fid, pn, ident

    ffid, fpn, father_id = parent("ER32016", "ER32017")
    mfid, mpn, mother_id = parent("ER32009", "ER32010")

    father_by = num(df["ER32018"]).where(
        lambda s: ~s.isin(YEAR_MISSING) & s.between(1800, 2020)
    )

    age17 = clean_age(df["ER34504"])
    age19 = clean_age(df["ER34704"])
    birth_year = (2017 - age17).fillna(2019 - age19)

    individuals = pd.DataFrame({
        "person_id": pid,
        "fid1968": num(df["ER30001"]).astype("int64"),
        "pn": num(df["ER30002"]).astype("int64"),
        "sex": num(df["ER32000"]).astype("Int64"),
        "father_fid1968": ffid.astype("Int64"),
        "father_pn": fpn.astype("Int64"),
        "father_id": father_id.astype("Int64"),
        "mother_fid1968": mfid.astype("Int64"),
        "mother_pn": mpn.astype("Int64"),
        "mother_id": mother_id.astype("Int64"),
        "father_birth_year": father_by.astype("Int64"),
        "birth_year": birth_year.astype("Int64"),
    })

    frames = []
    for survey_year, income_year, income_var, interview_var, seq_var, rel_var, age_var in WAVES:
        rel = num(df[rel_var])
        seq = num(df[seq_var])
        # membership: a real relationship code, not merely an inherited ID
        in_wave = rel > 0

        observed = (
            clean_age(df.loc[in_wave, age_var])
            if age_var
            else pd.Series(np.nan, index=df.index[in_wave], dtype="float64")
        )
        derived = (survey_year - birth_year.loc[in_wave]).where(
            lambda s: s >= 0                      # not yet born -> unknown
        )
        age = observed.fillna(derived)
        age_source = pd.Series(
            np.where(observed.notna(), "observed", np.where(derived.notna(), "derived", None)),
            index=age.index,
        )

        codes = OWN_FAMILY_CODES["early" if survey_year <= 1982 else "late"]
        frames.append(pd.DataFrame({
            "person_id": pid[in_wave].to_numpy(),
            "survey_year": survey_year,
            "income_year": income_year,
            "family_income": clean_income(df.loc[in_wave, income_var], survey_year).to_numpy(),
            "age": age.to_numpy(),
            "age_source": age_source.to_numpy(),
            "sequence_number": seq[in_wave].to_numpy(),
            "relationship_to_head": rel[in_wave].to_numpy(),
            "is_own_family": rel[in_wave].isin(codes).astype(int).to_numpy(),
        }))

    annual = pd.concat(frames, ignore_index=True)
    annual = annual.sort_values(["person_id", "survey_year"], ignore_index=True)

    waves = pd.DataFrame(WAVES, columns=[
        "survey_year", "income_year", "income_var", "interview_var",
        "seq_var", "relationship_var", "age_var",
    ])

    raw = df.copy()
    raw.insert(0, "person_id", pid.to_numpy())

    if DB.exists():
        DB.unlink()

    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON;")
    con.executescript("""
        CREATE TABLE waves (
            survey_year INTEGER PRIMARY KEY,
            income_year INTEGER NOT NULL,
            income_var TEXT NOT NULL,
            interview_var TEXT NOT NULL,
            seq_var TEXT NOT NULL,
            relationship_var TEXT NOT NULL,
            age_var TEXT
        );
        CREATE TABLE variables (
            code TEXT PRIMARY KEY,
            label TEXT NOT NULL
        );
        CREATE TABLE individuals (
            person_id INTEGER PRIMARY KEY,
            fid1968 INTEGER NOT NULL,
            pn INTEGER NOT NULL,
            sex INTEGER CHECK (sex IN (1, 2)),
            father_fid1968 INTEGER,
            father_pn INTEGER,
            father_id INTEGER,
            mother_fid1968 INTEGER,
            mother_pn INTEGER,
            mother_id INTEGER,
            father_birth_year INTEGER,
            birth_year INTEGER
        );
        CREATE TABLE annual_income (
            person_id INTEGER NOT NULL REFERENCES individuals(person_id),
            survey_year INTEGER NOT NULL REFERENCES waves(survey_year),
            income_year INTEGER NOT NULL,
            family_income REAL,
            age REAL,
            age_source TEXT CHECK (age_source IN ('observed', 'derived')),
            sequence_number INTEGER,
            relationship_to_head INTEGER,
            is_own_family INTEGER NOT NULL CHECK (is_own_family IN (0, 1)),
            PRIMARY KEY (person_id, survey_year)
        );
        CREATE VIEW parent_child AS
            SELECT person_id AS child_id, father_id AS parent_id, 'father' AS relation
            FROM individuals WHERE father_id IS NOT NULL
            UNION ALL
            SELECT person_id, mother_id, 'mother'
            FROM individuals WHERE mother_id IS NOT NULL;
    """)
    waves.to_sql("waves", con, if_exists="append", index=False)
    labels.to_sql("variables", con, if_exists="append", index=False)
    raw.to_sql("psid_raw", con, if_exists="replace", index=False)
    individuals.to_sql("individuals", con, if_exists="append", index=False)
    annual.to_sql("annual_income", con, if_exists="append", index=False)
    con.executescript("""
        CREATE INDEX idx_ai_year ON annual_income(survey_year);
        CREATE INDEX idx_ai_person ON annual_income(person_id);
        CREATE INDEX idx_ind_father ON individuals(father_id);
        CREATE INDEX idx_ind_mother ON individuals(mother_id);
    """)
    con.commit()

    q = lambda sql: con.execute(sql).fetchone()[0]
    checks = {
        "individuals": q("SELECT COUNT(*) FROM individuals"),
        "annual_income": q("SELECT COUNT(*) FROM annual_income"),
        "own-family rows": q("SELECT COUNT(*) FROM annual_income WHERE is_own_family = 1"),
        "psid_raw": q("SELECT COUNT(*) FROM psid_raw"),
        "parent_child": q("SELECT COUNT(*) FROM parent_child"),
        "father links": q("SELECT COUNT(*) FROM individuals WHERE father_id IS NOT NULL"),
        "mother links": q("SELECT COUNT(*) FROM individuals WHERE mother_id IS NOT NULL"),
    }
    by_wave = con.execute("""
        SELECT survey_year, COUNT(*), SUM(family_income IS NOT NULL),
               SUM(is_own_family), SUM(age IS NOT NULL),
               ROUND(AVG(family_income), 0)
        FROM annual_income GROUP BY survey_year ORDER BY survey_year
    """).fetchall()

    lines = ["PSID extract J366413 — database summary", "=" * 52, ""]
    lines += [f"{k:20s} {v:>10,}" for k, v in checks.items()]
    lines += ["", "person-wave coverage", "-" * 52,
              "year   rows    income   own-FU   age    mean income"]
    lines += [f"{y}  {r:>6,}  {i:>7,}  {o:>7,}  {a:>6,}  {m:>12,.0f}"
              for y, r, i, o, a, m in by_wave]
    print("\n".join(lines))
    con.close()


if __name__ == "__main__":
    build()
