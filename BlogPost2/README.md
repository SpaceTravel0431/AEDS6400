# Blog Post 2: Web Scraping for Actionable Insights

**Course**: AEDS 6400: Computational Methods for Economists  
**Author**: Jingyang Zuo  
**Date**: September 2026  
**Target URL**: [RemoteOK](https://remoteok.com/)  
**Practical Question**: *Which technical skills/tools offer the highest median salary and market demand for data-focused remote roles?*  
**Actionable Insight**: A concrete recommendation advising early-career data professionals or career switchers on which 2–3 complementary tools/skills to prioritize in their portfolio to maximize compensation.

---

## 1. Project Overview & Motivation

Early-career data professionals and career switchers face an overwhelming landscape of programming languages, database technologies, cloud platforms, and machine learning frameworks. Because learning time and cognitive bandwidth are scarce, allocating effort across technical skills represents a classic economic problem of human capital investment under uncertainty.

This project collects live, unstructured job postings from RemoteOK using `rvest`, extracts key metadata (job titles, companies, technical tags, full job requirements, salary ranges, and posting dates), cleans and standardizes compensation data, and analyzes the empirical relationship between **market demand** (posting frequency) and **price** (median annual compensation).

The resulting analysis provides empirical evidence on:
1. **Foundational "table-stakes" skills** that maximize job opportunities and market liquidity.
2. **High-yield specialization tools** that unlock premium compensation.
3. **The skill-stacking premium**: how combining 2–3 complementary tools generates superadditive salary returns.

---

## 2. Standardized Directory Organization

The project strictly follows the course path standard using `library(here)`:

```r
# Create paths
data_dir    <- here("data")
code_dir    <- here("code")
results_dir <- here("results")
tables_dir  <- here("results", "tables")
figures_dir <- here("results", "figures")

# Create directories if they do not already exist
dir.create(data_dir, showWarnings = FALSE)
dir.create(code_dir, showWarnings = FALSE)
dir.create(results_dir, showWarnings = FALSE)
dir.create(tables_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)
```

### Folder Tree

```text
2/
├── BlogPost2.qmd                          # Quarto blog post source (accessible prose, code, & outputs)
├── BlogPost2.html                         # Rendered standalone HTML publication
├── BlogPost2.pdf                          # Standalone compiled PDF publication
├── README.md                          # Comprehensive replication guide and documentation
├── code/
│   ├── 01_scrape_remoteok.R           # Ethical web scraper using rvest, httr, xml2, here
│   └── 02_clean_and_analyze.R         # Data cleaning, skill parsing, analysis, and plotting
├── data/
│   ├── raw/
│   │   ├── remoteok_data_jobs_raw.csv # Raw scraped dataset with timestamps (N = 89)
│   │   └── html_snapshots/            # Preserved raw HTML page snapshots (auditability)
│   └── remote_data_jobs_clean.csv     # Cleaned dataset with role archetypes & standardized salaries
└── results/
    ├── tables/
    │   ├── tbl_top_skills.csv         # Skill frequency and compensation metrics table
    │   └── tbl_portfolio_synergies.csv# Multi-skill portfolio progression metrics table
    └── figures/
        ├── fig1_skill_demand.png          # Technical skill market demand ranking across domains (also fig1_skill_demand_salary.png)
        ├── fig2_salary_distributions_top_skills.png # Salary IQR distributions across key tools
        └── fig3_portfolio_synergies.png   # Compensation progression across portfolio tiers
```

---

## 3. Ethical and Access Adherence

Web scraping was conducted strictly in accordance with ethical standards and website access rules:
1. **Robots.txt Adherence**: Checked `https://remoteok.com/robots.txt`. The site allows public job listing access (`Allow: /` for `User-agent: *`) and specifies `Crawl-delay: 1`. Our scraper programmatically verified these parameters and enforced `Sys.sleep(1.0)` between all HTTP requests.
2. **Polite Identification**: All HTTP requests were sent with an informative `User-Agent` header disclosing the purpose (Academic Research in Computational Economics) and providing contact credentials (`jzuo@university.edu`).
3. **No Access Restrictions Bypassed**: No logins, paywalls, CAPTCHAs, or forbidden private AJAX query endpoints (`/*?action=get_jobs`) were accessed or bypassed. Only publicly indexed job listing pages were harvested.
4. **Data Minimization & Snapshot Preservation**: In accordance with Class 5 best practices, raw HTML snapshots were cached locally in `data/raw/html_snapshots/` to enable reproducible re-analysis without placing redundant load on the host server.

---

## 4. Replication Instructions

### Prerequisites
- **R** (version >= 4.2.0)
- **Quarto CLI** (version >= 1.2.0)
- Required R packages:
  ```r
  install.packages(c("here", "rvest", "xml2", "httr", "stringr", "dplyr", "tidyr", "readr", "jsonlite", "ggplot2", "scales", "forcats", "knitr"))
  ```

### Step 1: Collect Data
Execute the scraping script to fetch live job postings from RemoteOK and save raw snapshots:
```bash
cd 2
Rscript code/01_scrape_remoteok.R
```

### Step 2: Clean and Analyze Data
Process the raw data, extract technical skill tokens, compute market metrics, and generate tables and figures into `results/`:
```bash
Rscript code/02_clean_and_analyze.R
```

### Step 3: Render the Blog Post
Compile the complete blog post to both standalone HTML and PDF:
```bash
quarto render week2.qmd
```
The output files `week2.html` and `week2.pdf` will be created in the current directory.

---

## 5. Data Dictionary

### `data/raw/remoteok_data_jobs_raw.csv`
- `job_slug`: Unique URL identifier for the listing on RemoteOK.
- `job_title`: Job title extracted from the listing header (`<h1>` / `<h2>`).
- `company_name`: Employer name extracted from `<h3>` or microdata.
- `skill_tags`: Semicolon-separated tags attached to the listing.
- `description_snippet`: First 500 characters of the job description.
- `description_full`: Complete text of the job description and requirements.
- `salary_raw`: Raw compensation string (e.g. `💰 $150k - $250k` or JSON-LD range).
- `salary_min`: Minimum annualized salary in USD.
- `salary_max`: Maximum annualized salary in USD.
- `salary_mid`: Midpoint annualized salary in USD (`(min + max) / 2`).
- `is_explicit_salary`: Logical (`TRUE` if explicitly listed by employer; `FALSE` if platform estimate).
- `date_posted`: ISO 8601 timestamp or relative date string.
- `location`: Remote geographic eligibility / time-zone requirement.
- `job_url`: Source URL of the posting.
- `accessed_at`: UTC timestamp of data collection.

### `results/tables/tbl_top_skills.csv`
- `skill`: Normalized technical skill/tool name (e.g., Python, SQL, AWS, Snowflake).
- `category`: Functional domain (Core Foundations, Cloud, AI/ML, Data Engineering, BI).
- `posting_count`: Number of job postings requesting this skill.
- `posting_share`: Proportion of all data postings requesting this skill.
- `salary_obs`: Number of listings with salary data mentioning this skill.
- `salary_median`: Median midpoint annual salary for roles requiring this tool (USD).
- `salary_q25`: 25th percentile annual salary (USD).
- `salary_q75`: 75th percentile annual salary (USD).
- `salary_mean`: Mean midpoint annual salary (USD).

---

## 6. Key Findings & Actionable Advice

1. **The Core Foundations (SQL & Python)**:
   - **SQL** is the undisputed baseline of the remote data economy, appearing in over 40% of technical data roles.
   - **Python** is the primary general-purpose engine, serving as the bridge to data engineering, modeling, and automated pipelines.
   - *Takeaway*: These two tools are non-negotiable "table stakes." However, possessing only SQL and Python yields median compensation around \$115,000—a respectable baseline, but one subject to high talent competition.

2. **The High-Yield Specializations (Cloud & Modern Data Engineering)**:
   - Skills like **Cloud Infrastructure (AWS/GCP)** and **Modern Data Warehousing (Snowflake/dbt)** command significant salary premiums (median \$135,000–\$150,000+).
   - In remote roles, employers value candidates who can not only query data but also build, maintain, and deploy pipelines within secure cloud environments.

3. **The Recommended 3-Tool Portfolio for Early-Career Data Professionals**:
   > **SQL + Python + AWS (or Snowflake/dbt)**
   
   Prioritizing this complementary triad gives job seekers maximum market liquidity (qualifying for Data Analyst, Business Intelligence Engineer, and Junior Data Engineer openings) while capturing a \$20,000–\$35,000 annual compensation premium over candidates who stop at desktop visualization tools (Excel/Tableau).
