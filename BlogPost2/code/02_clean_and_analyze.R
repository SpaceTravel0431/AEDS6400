# ==============================================================================
# 02_clean_and_analyze.R
# Blog Post 2: Web Scraping for Actionable Insights
# Author: Jingyang Zuo
# Description: Cleans scraped RemoteOK data jobs, parses technical skill keywords
#              from tags and descriptions, evaluates market demand vs. median
#              compensation, analyzes skill synergies, and generates figures
#              and tables into the standardized results directory.
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(stringr)
  library(ggplot2)
  library(scales)
  library(forcats)
  library(knitr)
  library(ggrepel)
})

# 1. Create and Define Paths Using here()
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

raw_file <- here("data", "raw", "remoteok_data_jobs_raw.csv")

if (!file.exists(raw_file)) {
  stop("Raw data file not found! Expected at: ", raw_file)
}

cat("Loading raw scraped data from:", raw_file, "\n")
raw_data <- read_csv(raw_file, show_col_types = FALSE)
cat("Loaded", nrow(raw_data), "job postings.\n")

# 2. Data Cleaning & Role Classification
cat("Cleaning job postings and standardizing variables...\n")

clean_data <- raw_data |>
  filter(!is.na(job_title), job_title != "") |>
  mutate(
    job_title = str_trim(job_title),
    company_name = str_trim(company_name),
    salary_min = as.numeric(salary_min),
    salary_max = as.numeric(salary_max),
    salary_min = if_else(!is.na(salary_min) & salary_min > 0 & salary_min < 500, salary_min * 2000, salary_min),
    salary_max = if_else(!is.na(salary_max) & salary_max > 0 & salary_max < 500, salary_max * 2000, salary_max),
    salary_mid = (salary_min + salary_max) / 2,
    
    title_lower = tolower(job_title),
    role_archetype = case_when(
      str_detect(title_lower, "data engineer|pipeline|etl|warehouse") ~ "Data Engineering",
      str_detect(title_lower, "scientist|machine learning|ml|ai engineer|genai|deep learning") ~ "Data Science & AI",
      str_detect(title_lower, "database|dba|data steward|governance") ~ "Database & Governance",
      str_detect(title_lower, "power bi|tableau|bi analyst|business intelligence") ~ "BI & Visualization",
      str_detect(title_lower, "business analyst") ~ "Business Analytics",
      str_detect(title_lower, "analyst|analytics") ~ "Data Analytics",
      TRUE ~ "Other Data Specialist"
    )
  ) |>
  filter(is.na(salary_mid) | (salary_mid >= 20000 & salary_mid <= 500000))

cat("Cleaned dataset contains", nrow(clean_data), "valid data roles.\n")

# Save cleaned datasets in both data/ and data/processed/
write_csv(clean_data, here("data", "remote_data_jobs_clean.csv"))
proc_dir <- here("data", "processed")
dir.create(proc_dir, showWarnings = FALSE)
write_csv(clean_data, file.path(proc_dir, "remote_data_jobs_clean.csv"))

# 3. Technical Skill Dictionary & Extraction
skill_dict <- list(
  "SQL"                = "\\b(sql|postgresql|postgres|mysql|tsql|plsql|sqlite)\\b",
  "Python"             = "\\b(python|pandas|numpy|scipy)\\b",
  "R"                  = "\\b(rstats|tidyverse|ggplot2|shiny|\\br\\b)",
  "AWS"                = "\\b(aws|amazon web services|ec2|s3|redshift)\\b",
  "Azure / GCP"        = "\\b(azure|gcp|google cloud|bigquery)\\b",
  "Snowflake / dbt"    = "\\b(snowflake|dbt|data build tool)\\b",
  "Spark / Databricks" = "\\b(spark|pyspark|databricks|hadoop)\\b",
  "Docker / K8s"       = "\\b(docker|kubernetes|k8s|containers)\\b",
  "Tableau / PowerBI"  = "\\b(tableau|power bi|powerbi|looker|bi dashboard)\\b",
  "Excel / Sheets"     = "\\b(excel|spreadsheets|sheets)\\b",
  "Machine Learning"   = "\\b(machine learning|scikit-learn|xgboost|random forest)\\b",
  "AI & LLMs"          = "\\b(ai|llm|llms|deep learning|nlp|generative ai|genai|gpt|claude|agent)\\b",
  "Data Pipelines / ETL" = "\\b(etl|elt|data pipeline|airflow|kafka|data warehousing)\\b",
  "Git / CI/CD"        = "\\b(git|github|gitlab|ci/cd|version control)\\b",
  "Statistics / Econometrics" = "\\b(statistics|statistical|econometrics|ab testing|hypothesis)\\b"
)

skill_records <- list()
for (i in seq_len(nrow(clean_data))) {
  search_text <- paste(
    clean_data$job_title[i],
    clean_data$skill_tags[i],
    clean_data$description_full[i],
    sep = " "
  )
  search_text_lower <- tolower(search_text)
  
  matched_skills <- names(skill_dict)[sapply(skill_dict, function(pat) {
    str_detect(search_text_lower, pat)
  })]
  
  if (length(matched_skills) > 0) {
    skill_records[[length(skill_records) + 1]] <- tibble(
      job_slug = clean_data$job_slug[i],
      job_title = clean_data$job_title[i],
      company_name = clean_data$company_name[i],
      role_archetype = clean_data$role_archetype[i],
      salary_mid = clean_data$salary_mid[i],
      is_explicit_salary = clean_data$is_explicit_salary[i],
      skill = matched_skills
    )
  }
}

job_skills_long <- bind_rows(skill_records)

# 4. Compute Market Metrics by Skill
total_jobs <- nrow(clean_data)

skill_metrics <- job_skills_long |>
  group_by(skill) |>
  summarize(
    posting_count = n(),
    posting_share = posting_count / total_jobs,
    salary_obs = sum(!is.na(salary_mid)),
    salary_median = median(salary_mid, na.rm = TRUE),
    salary_q25 = quantile(salary_mid, 0.25, na.rm = TRUE),
    salary_q75 = quantile(salary_mid, 0.75, na.rm = TRUE),
    salary_mean = mean(salary_mid, na.rm = TRUE),
    .groups = "drop"
  ) |>
  filter(posting_count >= 3) |>
  arrange(desc(posting_share)) |>
  mutate(
    category = case_when(
      skill %in% c("SQL", "Python", "R", "Excel / Sheets", "Statistics / Econometrics") ~ "Core Data Foundations",
      skill %in% c("AWS", "Azure / GCP", "Docker / K8s", "Git / CI/CD") ~ "Cloud & Infrastructure",
      skill %in% c("Machine Learning", "AI & LLMs") ~ "AI & Advanced Modeling",
      skill %in% c("Snowflake / dbt", "Spark / Databricks", "Data Pipelines / ETL") ~ "Data Engineering & Warehousing",
      TRUE ~ "BI & Reporting"
    )
  )

# Save skill metrics table to results/tables/ and data/processed/
write_csv(skill_metrics, file.path(tables_dir, "tbl_top_skills.csv"))
write_csv(skill_metrics, file.path(proc_dir, "skill_market_metrics.csv"))

# 5. Skill-Stacking & Portfolio Progression
portfolio_classified <- clean_data |>
  filter(!is.na(salary_mid)) |>
  mutate(
    search_text = tolower(paste(job_title, skill_tags, description_full, sep = " ")),
    has_sql = str_detect(search_text, skill_dict[["SQL"]]),
    has_python = str_detect(search_text, skill_dict[["Python"]]),
    has_cloud = str_detect(search_text, paste(skill_dict[["AWS"]], skill_dict[["Azure / GCP"]], skill_dict[["Docker / K8s"]], sep = "|")),
    has_bi = str_detect(search_text, paste(skill_dict[["Tableau / PowerBI"]], skill_dict[["Excel / Sheets"]], sep = "|")),
    has_de = str_detect(search_text, paste(skill_dict[["Snowflake / dbt"]], skill_dict[["Spark / Databricks"]], skill_dict[["Data Pipelines / ETL"]], sep = "|")),
    has_aiml = str_detect(search_text, paste(skill_dict[["Machine Learning"]], skill_dict[["AI & LLMs"]], sep = "|")),
    
    portfolio_tier = case_when(
      has_sql & has_python & (has_cloud | has_de) & has_aiml ~ "Tier 4: Full-Stack (SQL + Python + Cloud/DE + AI)",
      has_sql & has_python & (has_cloud | has_de) ~ "Tier 3A: Data Engineer (SQL + Python + Cloud/DE)",
      has_sql & has_python & has_aiml ~ "Tier 3B: Applied AI / DS (SQL + Python + AI/ML)",
      has_sql & has_python ~ "Tier 2: Core Data Stack (SQL + Python)",
      has_sql | has_python ~ "Tier 1: Single Foundational Tool (SQL or Python)",
      TRUE ~ "Tier 0: Traditional BI / Office Only"
    )
  )

portfolio_summary <- portfolio_classified |>
  group_by(portfolio_tier) |>
  summarize(
    n_postings = n(),
    median_salary = median(salary_mid, na.rm = TRUE),
    q25_salary = quantile(salary_mid, 0.25, na.rm = TRUE),
    q75_salary = quantile(salary_mid, 0.75, na.rm = TRUE),
    mean_salary = mean(salary_mid, na.rm = TRUE),
    .groups = "drop"
  ) |>
  arrange(portfolio_tier)

write_csv(portfolio_summary, file.path(tables_dir, "tbl_portfolio_synergies.csv"))
write_csv(portfolio_summary, file.path(proc_dir, "portfolio_synergies.csv"))

# 6. Generate Publication Visualizations into results/figures/
theme_post <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 14, color = "#1a252f", margin = margin(b = 6)),
    plot.subtitle = element_text(color = "#555555", size = 10.5, margin = margin(b = 12)),
    plot.caption = element_text(color = "#777777", size = 8.5, hjust = 0, margin = margin(t = 10)),
    axis.title = element_text(face = "bold", size = 10.5, color = "#2c3e50"),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#ebebeb", linewidth = 0.5),
    legend.position = "bottom",
    legend.title = element_text(face = "bold", size = 9.5)
  )

# Figure 1: Technical Skill Market Demand Across Remote Data Roles
fig1 <- skill_metrics |>
  mutate(skill = fct_reorder(skill, posting_share)) |>
  ggplot(aes(x = posting_share, y = skill, fill = category)) +
  geom_col(width = 0.72, alpha = 0.9) +
  geom_text(
    aes(label = paste0(percent(posting_share, accuracy = 0.1), " (n=", posting_count, ")")),
    hjust = -0.12,
    size = 3.5,
    fontface = "bold",
    color = "#2c3e50"
  ) +
  scale_x_continuous(
    labels = label_percent(accuracy = 1),
    limits = c(0, 0.65),
    breaks = seq(0, 0.6, by = 0.1),
    expand = expansion(mult = c(0, 0.04))
  ) +
  scale_fill_manual(
    values = c(
      "Core Data Foundations" = "#2980b9",
      "Cloud & Infrastructure" = "#e67e22",
      "AI & Advanced Modeling" = "#8e44ad",
      "Data Engineering & Warehousing" = "#27ae60",
      "BI & Reporting" = "#16a085"
    ),
    name = "Skill Domain"
  ) +
  labs(
    title = "Market Demand Across Technical Skills in Remote Data Roles",
    subtitle = "Percentage of remote data job postings requesting each technical skill (RemoteOK, N = 88 roles)",
    x = "Market Demand (Share of Data Postings Requesting Skill)",
    y = NULL,
    caption = "Source: RemoteOK.com postings scraped with rvest. Filtered to skills appearing in >= 3 postings."
  ) +
  theme_post +
  theme(
    axis.text.y = element_text(face = "bold", size = 10, color = "#2c3e50"),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(color = "#ebebeb", linewidth = 0.5)
  ) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))

ggsave(file.path(figures_dir, "fig1_skill_demand.png"), fig1, width = 9.8, height = 6.4, dpi = 300)
#ggsave(file.path(figures_dir, "fig1_skill_demand_salary.png"), fig1, width = 9.8, height = 6.4, dpi = 300)

# Figure 2: Salary Dispersion Across Top Demanded Tools
top_skills_list <- skill_metrics$skill[1:min(10, nrow(skill_metrics))]
job_skills_top <- job_skills_long |>
  filter(skill %in% top_skills_list, !is.na(salary_mid)) |>
  mutate(skill = fct_reorder(skill, salary_mid, .fun = median))

fig2 <- ggplot(job_skills_top, aes(x = skill, y = salary_mid, fill = skill)) +
  geom_boxplot(alpha = 0.75, outlier.shape = 21, outlier.size = 2, outlier.color = "#7f8c8d", show.legend = FALSE) +
  stat_summary(fun = median, geom = "point", shape = 18, size = 3.5, color = "#c0392b", show.legend = FALSE) +
  coord_flip() +
  scale_y_continuous(labels = label_dollar(scale = 1e-3, suffix = "K"), breaks = seq(20000, 300000, by = 40000)) +
  scale_fill_viridis_d(option = "mako", begin = 0.25, end = 0.85) +
  labs(
    title = "Salary Distribution Across Top Demanded Technical Skills",
    subtitle = "Boxplots show IQR; red diamonds indicate median annual salary",
    x = "Technical Skill / Tool",
    y = "Annual Listed Compensation (USD)",
    caption = "Source: Scraped from RemoteOK.com with rvest. Filtered to top 10 most demanded skills."
  ) +
  theme_post

ggsave(file.path(figures_dir, "fig2_salary_distributions_top_skills.png"), fig2, width = 8.8, height = 5.6, dpi = 300)

# Figure 3: Skill-Stacking Premium (Portfolio Bundling)
fig3 <- ggplot(portfolio_summary, aes(x = fct_rev(portfolio_tier), y = median_salary, fill = portfolio_tier)) +
  geom_col(width = 0.65, alpha = 0.85, show.legend = FALSE) +
  geom_errorbar(aes(ymin = q25_salary, ymax = q75_salary), width = 0.2, color = "#2c3e50", linewidth = 0.7) +
  geom_text(
    aes(label = paste0(dollar(median_salary, scale = 1e-3, suffix = "K"), "\n(n=", n_postings, ")")),
    hjust = -0.15, size = 3.6, fontface = "bold"
  ) +
  coord_flip() +
  scale_y_continuous(labels = label_dollar(scale = 1e-3, suffix = "K"), limits = c(0, max(portfolio_summary$q75_salary) * 1.25)) +
  scale_fill_brewer(palette = "Blues") +
  labs(
    title = "The Skill-Stacking Premium: Progression in the Remote Data Market",
    subtitle = "Moving from isolated single tools to complementary multi-skill portfolios",
    x = "Portfolio Skill Bundle",
    y = "Median Listed Salary (USD / Year, with IQR Error Bars)",
    caption = "Source: Scraped from RemoteOK.com with rvest. Error bars denote 25th to 75th percentile salary ranges."
  ) +
  theme_post

ggsave(file.path(figures_dir, "fig3_portfolio_synergies.png"), fig3, width = 9.2, height = 5.4, dpi = 300)

cat("\nAll analyses, tables, and figures successfully saved to:\n")
cat("  Tables: ", tables_dir, "\n")
cat("  Figures:", figures_dir, "\n")
