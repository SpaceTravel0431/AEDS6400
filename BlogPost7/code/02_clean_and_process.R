# ==============================================================================
# 02_clean_and_process.R
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Blog Post 7: Interactive Data Visualization with Plotly
# Topic: Harmonization, 2019-Indexation, and Quadrant Classification
# ==============================================================================

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(lubridate)
})

cat("==============================================================================\n")
cat("Starting Labor Market Data Cleaning & Panel Construction...\n")
cat("==============================================================================\n")

base_dir <- if (dir.exists("data")) "." else if (dir.exists("7/data")) "7" else "."
raw_dir <- file.path(base_dir, "data", "raw")
proc_dir <- file.path(base_dir, "data", "processed")
tbl_dir <- file.path(base_dir, "results", "tables")

dir.create(proc_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tbl_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Load Metadata
states_meta <- read_csv(file.path(raw_dir, "states_metadata.csv"), show_col_types = FALSE)

# 2. Process National Series
cat("Loading and indexing National Benchmarks...\n")
us_emp <- read_csv(file.path(raw_dir, "PAYEMS.csv"), show_col_types = FALSE) %>%
  rename(date = date, us_emp = value)
us_ur <- read_csv(file.path(raw_dir, "UNRATE.csv"), show_col_types = FALSE) %>%
  rename(date = date, us_ur = value)
us_wage <- read_csv(file.path(raw_dir, "CES0500000003.csv"), show_col_types = FALSE) %>%
  rename(date = date, us_wage = value)

us_panel <- us_emp %>%
  inner_join(us_ur, by = "date") %>%
  inner_join(us_wage, by = "date") %>%
  mutate(
    date = as.Date(date),
    year = year(date),
    month = month(date)
  ) %>%
  filter(year >= 2018)

# Compute 2019 baseline means
us_base_emp <- mean(us_panel$us_emp[us_panel$year == 2019], na.rm = TRUE)
us_base_wage <- mean(us_panel$us_wage[us_panel$year == 2019], na.rm = TRUE)

us_panel <- us_panel %>%
  arrange(date) %>%
  mutate(date_prev = date %m-% months(12)) %>%
  left_join(
    us_panel %>% select(date, us_emp_prev = us_emp, us_wage_prev = us_wage),
    by = c("date_prev" = "date")
  ) %>%
  mutate(
    state = "US",
    state_name = "United States",
    cluster = "National Benchmark",
    emp = us_emp,
    ur = us_ur,
    wage = us_wage,
    emp_index = (us_emp / us_base_emp) * 100,
    wage_index = (us_wage / us_base_wage) * 100,
    emp_yoy = (us_emp / us_emp_prev - 1) * 100,
    wage_yoy = (us_wage / us_wage_prev - 1) * 100
  ) %>%
  select(date, year, month, state, state_name, cluster, emp, ur, wage, emp_index, wage_index, emp_yoy, wage_yoy)

# 3. Process State Series
cat("Processing 14 Representative States...\n")
state_dfs <- list()

for (i in seq_len(nrow(states_meta))) {
  st <- states_meta$state[i]
  st_name <- states_meta$state_name[i]
  st_clust <- states_meta$cluster[i]
  fips <- states_meta$fips[i]
  
  emp_file <- file.path(raw_dir, paste0(st, "NA.csv"))
  ur_file <- file.path(raw_dir, paste0(st, "UR.csv"))
  wage_file <- file.path(raw_dir, sprintf("SMU%s000000500000003.csv", fips))
  
  if (!file.exists(emp_file) || !file.exists(ur_file) || !file.exists(wage_file)) {
    stop(sprintf("Data validation error: Missing raw series file(s) for state %s (%s).", st, st_name))
  }
  
  df_emp <- read_csv(emp_file, show_col_types = FALSE) %>% rename(emp = value)
  df_ur <- read_csv(ur_file, show_col_types = FALSE) %>% rename(ur = value)
  df_wage <- read_csv(wage_file, show_col_types = FALSE) %>% rename(wage = value)
  
  st_df <- df_emp %>%
    inner_join(df_ur, by = "date") %>%
    inner_join(df_wage, by = "date") %>%
    mutate(
      date = as.Date(date),
      year = year(date),
      month = month(date),
      state = st,
      state_name = st_name,
      cluster = st_clust
    ) %>%
    filter(year >= 2018) %>%
    arrange(date)
  
  base_emp <- mean(st_df$emp[st_df$year == 2019], na.rm = TRUE)
  base_wage <- mean(st_df$wage[st_df$year == 2019], na.rm = TRUE)
  
  st_df <- st_df %>%
    mutate(date_prev = date %m-% months(12)) %>%
    left_join(
      st_df %>% select(date, emp_prev = emp, wage_prev = wage),
      by = c("date_prev" = "date")
    ) %>%
    mutate(
      emp_index = (emp / base_emp) * 100,
      wage_index = (wage / base_wage) * 100,
      emp_yoy = (emp / emp_prev - 1) * 100,
      wage_yoy = (wage / wage_prev - 1) * 100
    ) %>%
    select(date, year, month, state, state_name, cluster, emp, ur, wage, emp_index, wage_index, emp_yoy, wage_yoy)
  
  state_dfs[[st]] <- st_df
}

# Assert all 14 representative states were successfully processed
stopifnot("Data validation error: Expected exactly 14 states in processed panel" = length(state_dfs) == 14)

# Combine into monthly master panel (2019-01 onwards)
master_monthly <- bind_rows(state_dfs) %>%
  bind_rows(us_panel) %>%
  filter(year >= 2019) %>%
  arrange(state, date)

# Validate that every analyzed state and the US contains all 12 monthly observations for 2019-2024
expected_entities <- c("US", "NV", "FL", "HI", "CA", "NY", "WA", "TX", "OH", "PA", "AZ", "GA", "CO", "NC", "VA")
expected_grid <- tidyr::expand_grid(
  state = expected_entities,
  year = 2019:2024
)

obs_counts <- expected_grid %>%
  left_join(
    master_monthly %>%
      filter(year %in% 2019:2024) %>%
      count(state, year, name = "actual_n"),
    by = c("state", "year")
  ) %>%
  mutate(actual_n = coalesce(actual_n, 0L))

if (any(obs_counts$actual_n != 12)) {
  incomplete <- obs_counts %>% filter(actual_n != 12)
  stop(sprintf("Data completeness error: Incomplete monthly observations found:\n%s", 
               paste(capture.output(print(incomplete)), collapse = "\n")))
}
cat("Validation PASSED: All 15 entities (14 states + US) have 12 complete monthly observations per year across 2019-2024 (90 entity-years, 1,080 observations).\n")

write_csv(master_monthly, file.path(proc_dir, "state_labor_monthly_panel.csv"))
cat(sprintf("Saved monthly panel: %d rows across %d entities.\n", nrow(master_monthly), n_distinct(master_monthly$state)))

# 4. Construct Annual Panel (2020-2023) for Quadrant Analysis
cat("Constructing Annual Four-Quadrant Panel (2020-2023)...\n")

annual_panel <- master_monthly %>%
  filter(year %in% 2020:2023) %>%
  group_by(year, state, state_name, cluster) %>%
  summarise(
    avg_emp_index = mean(emp_index, na.rm = TRUE),
    avg_wage_index = mean(wage_index, na.rm = TRUE),
    avg_ur = mean(ur, na.rm = TRUE),
    avg_emp_yoy = mean(emp_yoy, na.rm = TRUE),
    avg_wage_yoy = mean(wage_yoy, na.rm = TRUE),
    .groups = "drop"
  )

# Add US benchmarks to annual panel
us_annual <- annual_panel %>%
  filter(state == "US") %>%
  select(year, us_emp_index = avg_emp_index, us_wage_index = avg_wage_index)

annual_panel <- annual_panel %>%
  inner_join(us_annual, by = "year") %>%
  filter(state != "US") %>%
  mutate(
    # Quadrant relative to pre-pandemic 100 baseline
    quadrant_100 = case_when(
      avg_emp_index >= 100 & avg_wage_index >= 100 ~ "Top-Right: Dual Recovery",
      avg_emp_index < 100 & avg_wage_index >= 100  ~ "Top-Left: Wage-Led Recovery",
      avg_emp_index >= 100 & avg_wage_index < 100  ~ "Bottom-Right: Employment-Led",
      TRUE                                         ~ "Bottom-Left: Dual Lagging"
    ),
    # Quadrant relative to US contemporaneous average
    quadrant_relative = case_when(
      avg_emp_index >= us_emp_index & avg_wage_index >= us_wage_index ~ "Quadrant I: Outperforming Both",
      avg_emp_index < us_emp_index & avg_wage_index >= us_wage_index  ~ "Quadrant II: Wage-Intensive",
      avg_emp_index >= us_emp_index & avg_wage_index < us_wage_index  ~ "Quadrant IV: Employment-Intensive",
      TRUE                                                            ~ "Quadrant III: Underperforming Both"
    )
  )

write_csv(annual_panel, file.path(proc_dir, "state_labor_annual_panel.csv"))
cat(sprintf("Saved annual panel: %d state-year observations.\n", nrow(annual_panel)))

# 5. Export Summary & Analytical Tables
cat("Exporting analytical tables to results/tables/...\n")

# Table 1: State Summary Statistics across Key Recovery Milestones
summary_table <- annual_panel %>%
  filter(year %in% c(2021, 2023)) %>%
  select(state, state_name, cluster, year, avg_emp_index, avg_wage_index, avg_ur) %>%
  pivot_wider(
    names_from = year,
    values_from = c(avg_emp_index, avg_wage_index, avg_ur)
  ) %>%
  arrange(cluster, desc(avg_emp_index_2023))

write_csv(summary_table, file.path(tbl_dir, "table1_state_summary_stats.csv"))

# Table 2: Quadrant Transition Matrix (reporting all 4 quadrants across all years)
all_quadrants <- c(
  "Top-Left: Wage-Led Recovery",
  "Top-Right: Dual Recovery",
  "Bottom-Left: Dual Lagging",
  "Bottom-Right: Employment-Led"
)

transition_table <- annual_panel %>%
  mutate(quadrant_100 = factor(quadrant_100, levels = all_quadrants)) %>%
  count(year, quadrant_100, .drop = FALSE) %>%
  pivot_wider(names_from = year, values_from = n, values_fill = 0)

write_csv(transition_table, file.path(tbl_dir, "table2_quadrant_distribution_by_year.csv"))

cat("==============================================================================\n")
cat("Data Processing Complete!\n")
cat("==============================================================================\n")
