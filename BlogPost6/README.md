# Blog Post 6 — Matching Parents and Children with SQL in Python

Replication package for a tutorial on using SQL inside Python to link parents and
children in PSID microdata, estimate the intergenerational elasticity (IGE), and
show why single-year income measures are biased.

## Data

PSID Data Center custom extract **J366413** (47,746 persons, 52 variables), from
the [PSID Data Center](https://simba.isr.umich.edu/). Files in `data/`:

| File | Description |
|---|---|
| `J366413.zip` | Original download |
| `J366413.xlsx` | 52 variables x 47,746 persons |
| `J366413_labels.txt` | Variable code to label mapping |
| `J366413_codebook.html` | Official codebook |
| `psid_intergen.db` | SQLite database built by `code/01_build_database.py` |

## Quick start

```bash
python3 code/01_build_database.py     # raw extract -> data/psid_intergen.db
python3 code/02_sql_queries.py        # parent-child links and duplicate checks
python3 code/03_income_measures.py    # single-year and multi-year income measures
python3 code/04_ige_analysis.py       # regressions, life-cycle, tables and figures
```

Requirements: Python 3.10+, pandas, numpy, statsmodels, matplotlib.
`01_build_database.py` reads the `.xlsx` directly; no manual conversion step is needed.


## Render the post

```bash
quarto render BlogPost6.qmd --to html   # self-contained BlogPost6.html
quarto render BlogPost6.qmd --to pdf    # BlogPost6.pdf
```

The HTML file embeds all figures, so it can be published as a single file.

## Repository layout

```text
6/
├── code/
│   ├── 01_build_database.py     # schema, cleaning, missing codes
│   ├── 02_sql_queries.py        # SELECT / JOIN / GROUP BY, duplicate checks
│   ├── 03_income_measures.py    # GROUP BY + AVG: single year vs multi-year
│   └── 04_ige_analysis.py       # IGE, life-cycle gradient, figures
├── data/                  # raw extract + SQLite database
├── results/
│   ├── tables/            # csv outputs
│   └── figures/           # png outputs
└── README.md
```

## Database schema

| Table | Rows | Contents |
|---|---|---|
| `waves` | 8 | survey year to income year and source variable names |
| `variables` | 52 | variable code to official label |
| `psid_raw` | 47,746 | delivered columns, raw missing codes preserved |
| `individuals` | 47,746 | sex, parent pointers, birth year |
| `annual_income` | 177,541 | person-wave long table |
| `parent_child` (view) | 68,674 | `child_id`, `parent_id`, `relation` |

## Measurement notes

1. `family_income` is **family** income. `is_own_family = 1` marks the rows where
   the person is the head, spouse, or partner of the family unit, i.e. the rows
   that can be read as that person's own income.
2. Relationship codes change in 1983: 1980-82 use 1/2/9, 1983-2019 use 10/20/22/30.
3. A positive interview number does not mean the person was in that wave;
   later-born persons inherit the family's 1980 ID. Membership requires a positive
   relationship code.
4. Missing codes: 0 = Inap, 999999 = top code, 9998/9999 = missing year;
   parent pointer 999 = not ascertained.

## Sample

Father-child pairs with positive income in 1980 (single-year measure) and at
least three of the five 1980-84 waves (multi-year measure); the child has
own-family income in 2015 and is aged 25-55. Main sample: **2,869 pairs**
(1,667 fathers). 

## Headline results

| Specification | IGE | Clustered SE | N |
|---|---|---|---|
| Single-year parent, single-year child | 0.343 | 0.044 | 2,869 |
| Multi-year parent, single-year child | 0.536 | 0.036 | 2,869 |
| Multi-year parent, multi-year child | 0.493 | 0.032 | 2,869 |

Life-cycle: IGE measured at child age 25-29 is 0.362 versus 0.587 at 35-41
(difference 0.225, p = 0.008, clustered by father).
