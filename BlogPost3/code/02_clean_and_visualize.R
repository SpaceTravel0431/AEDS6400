# ==============================================================================
# 02_clean_and_visualize.R
# Blog Post 3: Data Visualization with the U.S. Labor Market (IPUMS CPS)
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Description: Loads the official 1.12-million-row IPUMS CPS microdata extract,
#              applies person-level survey weights (WTFINL), constructs age and
#              education groups, computes Kitagawa-Oaxaca-Blinder shift-share
#              decomposition, dynamically exports summary tables, and generates
#              three distinct, non-redundant, publication-ready ggplot2 figures.
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(scales)
  library(forcats)
  library(knitr)
  library(grid)
  library(ipumsr)
})

here::i_am("code/02_clean_and_visualize.R")

# 1. Path Initialization
data_dir    <- here("data")
raw_dir     <- here("data", "raw")
derived_dir <- here("data", "derived")
results_dir <- here("results")
tables_dir  <- here("results", "tables")
figures_dir <- here("results", "figures")

dir.create(derived_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

# Function to identify matching DDI XML and CSV.GZ extract pair
find_matching_extract_files <- function(dir_path) {
  xml_files <- list.files(dir_path, pattern = "^cps_(\\d+)\\.xml$", full.names = TRUE)
  gz_files  <- list.files(dir_path, pattern = "^cps_(\\d+)\\.csv\\.gz$", full.names = TRUE)
  
  if (length(xml_files) == 0 || length(gz_files) == 0) return(NULL)
  
  xml_nums <- gsub("^.*cps_(\\d+)\\.xml$", "\\1", xml_files)
  gz_nums  <- gsub("^.*cps_(\\d+)\\.csv\\.gz$", "\\1", gz_files)
  
  common_nums <- intersect(xml_nums, gz_nums)
  if (length(common_nums) == 0) return(NULL)
  
  latest_num <- sort(common_nums, decreasing = TRUE)[1]
  list(
    ddi_file  = file.path(dir_path, paste0("cps_", latest_num, ".xml")),
    data_file = file.path(dir_path, paste0("cps_", latest_num, ".csv.gz")),
    number    = latest_num
  )
}

matched <- find_matching_extract_files(raw_dir)
if (is.null(matched)) {
  stop("Matching raw IPUMS extract files (.xml and .csv.gz) not found in data/raw! Run code/01_acquire_ipums_cps.R first.")
}

ddi_file  <- matched$ddi_file
data_file <- matched$data_file

# 2. Read Microdata and Filter Adult Civilian Universe
cat("Reading IPUMS CPS microdata (Extract #", matched$number, ") from: ", data_file, "...\n", sep = "")
ddi <- read_ipums_ddi(ddi_file)
cps_raw <- read_ipums_micro(
  ddi,
  data_file = data_file,
  vars = c("YEAR", "MONTH", "WTFINL", "AGE", "SEX", "EDUC", "EMPSTAT", "LABFORCE"),
  verbose = FALSE
)
cat("Loaded", nrow(cps_raw), "total person observations.\n")

cat("Filtering civilian noninstitutional population aged 16+...\n")
cps_adults <- cps_raw |>
  filter(AGE >= 16, LABFORCE %in% c(1, 2), WTFINL > 0) |>
  mutate(
    in_lf = as.numeric(LABFORCE == 2),
    age_group = case_when(
      AGE >= 16 & AGE <= 24 ~ "16-24 Youth",
      AGE >= 25 & AGE <= 54 ~ "25-54 Prime-Age",
      AGE >= 55 & AGE <= 64 ~ "55-64 Mature",
      AGE >= 65             ~ "65+ Older"
    ),
    sex_label = if_else(SEX == 1, "Male", "Female"),
    educ_cat = case_when(
      EDUC < 73 ~ "Less than HS",
      EDUC == 73 ~ "High School",
      EDUC %in% c(80, 81, 90, 91, 92, 100) ~ "Some College/Assoc",
      EDUC >= 110 & EDUC <= 125 ~ "Bachelor or Higher",
      TRUE ~ "Other"
    )
  )
cat("Retained", nrow(cps_adults), "civilian adult observations.\n\n")

# 3. Dynamic Calculation & Export: Table 1 (Multi-Year Summary)
cat("Computing Table 1: Multi-Year Summary by Age Group...\n")
by_group <- cps_adults |>
  group_by(YEAR, age_group) |>
  summarise(
    n = n(),
    weighted_pop = sum(WTFINL),
    weighted_lfpr = weighted.mean(in_lf, WTFINL),
    unweighted_lfpr = mean(in_lf),
    .groups = "drop"
  )

overall <- cps_adults |>
  group_by(YEAR) |>
  summarise(
    age_group = "Overall (16+)",
    n = n(),
    weighted_pop = sum(WTFINL),
    weighted_lfpr = weighted.mean(in_lf, WTFINL),
    unweighted_lfpr = mean(in_lf),
    .groups = "drop"
  )

yearly_totals <- overall |>
  select(YEAR, total_n = n, total_weighted_pop = weighted_pop)

tbl_lfp_summary <- bind_rows(by_group, overall) |>
  left_join(yearly_totals, by = "YEAR") |>
  mutate(
    sample_share = n / total_n,
    population_share = weighted_pop / total_weighted_pop
  ) |>
  select(
    year = YEAR, age_group, weighted_lfp = weighted_lfpr, unweighted_lfp = unweighted_lfpr,
    population_share, sample_share
  ) |>
  arrange(year, factor(age_group, levels = c("25-54 Prime-Age", "Overall (16+)", "16-24 Youth", "55-64 Mature", "65+ Older")))

write_csv(tbl_lfp_summary, here("results", "tables", "tbl_lfp_summary_by_age.csv"))
write_csv(tbl_lfp_summary, here("data", "derived", "cps_lfp_clean.csv"))
cat("Exported: results/tables/tbl_lfp_summary_by_age.csv and data/derived/cps_lfp_clean.csv\n")

# 4. Dynamic Calculation & Export: Table 2 (Unweighted vs. Weighted Comparison in 2024)
cat("Computing Table 2: Survey Weighting Bias in 2024...\n")
adults_2024 <- cps_adults |> filter(YEAR == 2024)
tot_n_2024 <- nrow(adults_2024)
tot_pop_2024 <- sum(adults_2024$WTFINL)

tbl_weights_groups <- adults_2024 |>
  group_by(age_group) |>
  summarise(
    sample_count_unweighted = n(),
    sample_share_unweighted = n() / tot_n_2024,
    population_est_weighted = sum(WTFINL),
    population_share_weighted = sum(WTFINL) / tot_pop_2024,
    unweighted_lfpr = mean(in_lf),
    weighted_lfpr = weighted.mean(in_lf, WTFINL),
    .groups = "drop"
  ) |>
  rename(demographic_group = age_group)

tbl_weights_total <- adults_2024 |>
  summarise(
    demographic_group = "Civilian Total (16+)",
    sample_count_unweighted = n(),
    sample_share_unweighted = 1.000,
    population_est_weighted = sum(WTFINL),
    population_share_weighted = 1.000,
    unweighted_lfpr = mean(in_lf),
    weighted_lfpr = weighted.mean(in_lf, WTFINL)
  )

tbl_unweighted_vs_weighted <- bind_rows(tbl_weights_groups, tbl_weights_total) |>
  mutate(
    weighting_bias_pp = round((unweighted_lfpr - weighted_lfpr) * 100, 1)
  )

write_csv(tbl_unweighted_vs_weighted, here("results", "tables", "tbl_unweighted_vs_weighted.csv"))
cat("Exported: results/tables/tbl_unweighted_vs_weighted.csv\n")

# 5. Kitagawa-Oaxaca-Blinder Shift-Share Decomposition (2000 vs. 2024)
cat("Computing Shift-Share Demographic Decomposition (2000 vs. 2024)...\n")
d2000 <- cps_adults |> filter(YEAR == 2000)
d2024 <- cps_adults |> filter(YEAR == 2024)

tot_pop_2000 <- sum(d2000$WTFINL)
tot_pop_2024 <- sum(d2024$WTFINL)

agg_2000 <- weighted.mean(d2000$in_lf, d2000$WTFINL)
agg_2024 <- weighted.mean(d2024$in_lf, d2024$WTFINL)
total_delta_agg <- agg_2024 - agg_2000

g2000 <- d2000 |>
  group_by(age_group) |>
  summarise(pop_2000 = sum(WTFINL), lfpr_2000 = weighted.mean(in_lf, WTFINL), .groups = "drop") |>
  mutate(share_2000 = pop_2000 / tot_pop_2000)

g2024 <- d2024 |>
  group_by(age_group) |>
  summarise(pop_2024 = sum(WTFINL), lfpr_2024 = weighted.mean(in_lf, WTFINL), .groups = "drop") |>
  mutate(share_2024 = pop_2024 / tot_pop_2024)

tbl_shift_share <- left_join(g2000, g2024, by = "age_group") |>
  mutate(
    d_share = share_2024 - share_2000,
    d_lfpr = lfpr_2024 - lfpr_2000,
    p_bar = (lfpr_2000 + lfpr_2024) / 2,
    omega_bar = (share_2000 + share_2024) / 2,
    composition_effect = p_bar * d_share,
    rate_effect = omega_bar * d_lfpr,
    total_contribution = composition_effect + rate_effect,
    pct_of_total_change = (total_contribution / total_delta_agg) * 100
  )

decomp_total <- tibble(
  age_group = "Total (All Ages)",
  pop_2000 = tot_pop_2000,
  lfpr_2000 = agg_2000,
  share_2000 = 1.000,
  pop_2024 = tot_pop_2024,
  lfpr_2024 = agg_2024,
  share_2024 = 1.000,
  d_share = 0,
  d_lfpr = total_delta_agg,
  p_bar = (agg_2000 + agg_2024) / 2,
  omega_bar = 1.000,
  composition_effect = sum(tbl_shift_share$composition_effect),
  rate_effect = sum(tbl_shift_share$rate_effect),
  total_contribution = total_delta_agg,
  pct_of_total_change = 100.0
)

tbl_shift_share_full <- bind_rows(tbl_shift_share, decomp_total)
write_csv(tbl_shift_share_full, here("results", "tables", "tbl_shift_share_decomposition.csv"))
write_csv(tbl_shift_share_full, here("data", "derived", "cps_shift_share_decomposition.csv"))
cat("Exported: results/tables/tbl_shift_share_decomposition.csv and data/derived/cps_shift_share_decomposition.csv\n")

# 6. Gender Breakdown Within Prime-Age and Mature Workers
cat("Computing gender breakdown across cohorts...\n")
cps_gender <- cps_adults |>
  filter(age_group %in% c("25-54 Prime-Age", "55-64 Mature")) |>
  group_by(YEAR, age_group, sex_label) |>
  summarise(
    weighted_lfpr = weighted.mean(in_lf, WTFINL),
    unweighted_lfpr = mean(in_lf),
    .groups = "drop"
  ) |>
  mutate(
    subgroup = case_when(
      age_group == "25-54 Prime-Age" & sex_label == "Male"   ~ "Prime-Age Men (25-54)",
      age_group == "25-54 Prime-Age" & sex_label == "Female" ~ "Prime-Age Women (25-54)",
      age_group == "55-64 Mature"    & sex_label == "Male"   ~ "Mature Men (55-64)",
      age_group == "55-64 Mature"    & sex_label == "Female" ~ "Mature Women (55-64)"
    ),
    age_bracket = if_else(age_group == "25-54 Prime-Age", "25-54", "55-64")
  ) |>
  rename(year = YEAR, gender = sex_label)

write_csv(cps_gender, here("data", "derived", "cps_lfp_gender_age.csv"))
cat("Exported: data/derived/cps_lfp_gender_age.csv\n")

# 7. Educational Gradient Across Age Groups in 2024
cat("Computing educational gradient across age cohorts in 2024...\n")
cps_educ_gradient_2024 <- cps_adults |>
  filter(YEAR == 2024, educ_cat != "Other") |>
  group_by(age_group, educ_cat) |>
  summarise(
    n = n(),
    weighted_pop = sum(WTFINL),
    weighted_lfpr = weighted.mean(in_lf, WTFINL),
    .groups = "drop"
  ) |>
  mutate(
    educ_cat = factor(
      educ_cat,
      levels = c("Less than HS", "High School", "Some College/Assoc", "Bachelor or Higher")
    ),
    age_group = factor(
      age_group,
      levels = c("16-24 Youth", "25-54 Prime-Age", "55-64 Mature", "65+ Older")
    )
  )

write_csv(cps_educ_gradient_2024, here("data", "derived", "cps_educ_gradient_2024.csv"))
cat("Exported: data/derived/cps_educ_gradient_2024.csv\n\n")

# ==============================================================================
# VISUALIZATION PIPELINE (THREE SUBSTANTIVE, NON-REDUNDANT FIGURES)
# ==============================================================================

# 8. Figure 1: 30-Year Trends in U.S. Labor Force Participation Across Age Groups (1994-2024)
cat("Generating Figure 1: 30-Year Trends by Age Group...\n")

cps_plot_lfp <- tbl_lfp_summary |>
  mutate(
    age_group = factor(
      age_group,
      levels = c("25-54 Prime-Age", "Overall (16+)", "16-24 Youth", "55-64 Mature", "65+ Older")
    )
  )

recessions <- tibble(
  xmin = c(2001.2, 2007.9, 2020.1),
  xmax = c(2001.9, 2009.5, 2020.3)
)

fig1_lfp_trends <- ggplot() +
  geom_rect(
    data = recessions,
    aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
    fill = "#7f8c8d", alpha = 0.2, inherit.aes = FALSE
  ) +
  geom_line(
    data = cps_plot_lfp,
    aes(x = year, y = weighted_lfp, color = age_group, linetype = age_group),
    linewidth = 1.15
  ) +
  geom_point(
    data = cps_plot_lfp,
    aes(x = year, y = weighted_lfp, color = age_group),
    size = 2.4
  ) +
  scale_color_manual(
    values = c(
      "25-54 Prime-Age" = "#1f77b4",
      "Overall (16+)"   = "#2c3e50",
      "16-24 Youth"     = "#e74c3c",
      "55-64 Mature"    = "#27ae60",
      "65+ Older"       = "#8e44ad"
    ),
    name = "Demographic Group"
  ) +
  scale_linetype_manual(
    values = c(
      "25-54 Prime-Age" = "solid",
      "Overall (16+)"   = "dashed",
      "16-24 Youth"     = "solid",
      "55-64 Mature"    = "solid",
      "65+ Older"       = "solid"
    ),
    name = "Demographic Group"
  ) +
  scale_y_continuous(
    labels = label_percent(accuracy = 1),
    limits = c(0.10, 0.90),
    breaks = seq(0.10, 0.90, by = 0.10),
    expand = expansion(mult = c(0.02, 0.04))
  ) +
  scale_x_continuous(
    breaks = c(1994, 2000, 2004, 2008, 2010, 2014, 2018, 2021, 2024),
    limits = c(1994, 2024)
  ) +
  annotate(
    "text", x = 2008.7, y = 0.88,
    label = "Great Recession", size = 3.2, fontface = "italic", color = "#555555"
  ) +
  annotate(
    "text", x = 2021.0, y = 0.48,
    label = "COVID Shock", size = 3.0, fontface = "italic", color = "#555555"
  ) +
  labs(
    title = "Diverging Destinies: U.S. Labor Force Participation Rates by Age Group (1994–2024)",
    subtitle = "March Basic Monthly CPS weighted estimates (WTFINL) across nine benchmark years; lines connect observed years; shaded bars denote NBER recessions",
    x = "Survey Year",
    y = "Labor Force Participation Rate (%)",
    caption = "Source: IPUMS Current Population Survey (March 1994–2024). Sample universe: Civilian noninstitutional population aged 16+."
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 13.5, color = "#1a252f"),
    plot.subtitle = element_text(color = "#555555", size = 10.2, margin = margin(b = 10)),
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(color = "#777777", size = 8.5, margin = margin(t = 12))
  ) +
  guides(color = guide_legend(nrow = 1, byrow = TRUE))

ggsave(
  filename = here("results", "figures", "fig1_lfp_trends_by_age.png"),
  plot = fig1_lfp_trends,
  width = 9.5, height = 5.8, dpi = 300
)

# 9. Figure 2: Unpacking Heterogeneity — Gender Dynamics and Educational Gradients
cat("Generating Figure 2: Gender Divergence and Educational Gradient...\n")

p2a <- ggplot(cps_gender, aes(x = year, y = weighted_lfpr, color = subgroup)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.0) +
  scale_color_manual(
    values = c(
      "Prime-Age Men (25-54)"   = "#1f77b4",
      "Prime-Age Women (25-54)" = "#e91e63",
      "Mature Men (55-64)"      = "#27ae60",
      "Mature Women (55-64)"    = "#9b59b6"
    ),
    name = "Subgroup"
  ) +
  scale_y_continuous(
    labels = label_percent(accuracy = 1),
    limits = c(0.45, 0.95),
    breaks = seq(0.45, 0.95, by = 0.10)
  ) +
  scale_x_continuous(breaks = c(1994, 2000, 2004, 2008, 2010, 2014, 2018, 2021, 2024)) +
  labs(
    title = "Panel A: Gender Divergence in Prime-Age and Mature Workers (1994–2024)",
    subtitle = "Rising female participation cushioned prime-age male decline and propelled the surge among mature workers",
    x = "Survey Year",
    y = "Participation Rate (%)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 11.5, color = "#1a252f"),
    plot.subtitle = element_text(color = "#555555", size = 9),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  ) +
  guides(color = guide_legend(nrow = 1, byrow = TRUE))

p2b <- ggplot(cps_educ_gradient_2024, aes(x = age_group, y = weighted_lfpr, fill = educ_cat)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(
    aes(label = percent(weighted_lfpr, accuracy = 0.1)),
    position = position_dodge(width = 0.8),
    vjust = -0.4, size = 3.2, fontface = "bold"
  ) +
  scale_fill_manual(
    values = c(
      "Less than HS"        = "#e67e22",
      "High School"         = "#95a5a6",
      "Some College/Assoc"  = "#3498db",
      "Bachelor or Higher"  = "#2c3e50"
    ),
    name = "Educational Attainment"
  ) +
  scale_y_continuous(
    labels = label_percent(accuracy = 1),
    limits = c(0, 1.0),
    breaks = seq(0, 1.0, by = 0.20)
  ) +
  labs(
    title = "Panel B: The Educational Gradient in Participation across Generations (2024)",
    subtitle = "Higher educational attainment is strongly associated with greater labor market attachment across every stage of the life cycle",
    x = "Age Group",
    y = "Participation Rate (%)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 11.5, color = "#1a252f"),
    plot.subtitle = element_text(color = "#555555", size = 9),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  ) +
  guides(fill = guide_legend(nrow = 1, byrow = TRUE))

png(
  filename = here("results", "figures", "fig2_demographic_heterogeneity.png"),
  width = 10, height = 9, units = "in", res = 300
)
grid.newpage()
pushViewport(viewport(layout = grid.layout(2, 1, heights = unit(c(1, 1), "null"))))
print(p2a, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
print(p2b, vp = viewport(layout.pos.row = 2, layout.pos.col = 1))
dev.off()

# 10. Figure 3: Resolving the Paradox — Shift-Share Demographic Decomposition (2000-2024)
cat("Generating Figure 3: Shift-Share Demographic Decomposition...\n")

decomp_plot_data <- tbl_shift_share_full |>
  select(age_group, composition_effect, rate_effect) |>
  pivot_longer(
    cols = c(composition_effect, rate_effect),
    names_to = "component",
    values_to = "effect_pp"
  ) |>
  mutate(
    effect_pp = effect_pp * 100,
    component_label = if_else(
      component == "composition_effect",
      "Between-Group Demographic Aging (Composition Effect: -4.70 pp)",
      "Within-Group Behavioral Change (Rate Effect: +0.51 pp)"
    ),
    age_group = factor(
      age_group,
      levels = c("Total (All Ages)", "65+ Older", "55-64 Mature", "25-54 Prime-Age", "16-24 Youth")
    )
  )

fig3_shift_share <- ggplot(decomp_plot_data, aes(x = age_group, y = effect_pp, fill = component_label)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65) +
  geom_hline(yintercept = 0, linetype = "solid", color = "#333333", linewidth = 0.6) +
  geom_text(
    aes(
      label = sprintf("%+.2f pp", effect_pp),
      vjust = if_else(effect_pp >= 0, -0.4, 1.3)
    ),
    position = position_dodge(width = 0.75),
    size = 3.3, fontface = "bold"
  ) +
  scale_fill_manual(
    values = c(
      "Between-Group Demographic Aging (Composition Effect: -4.70 pp)" = "#d9534f",
      "Within-Group Behavioral Change (Rate Effect: +0.51 pp)"         = "#2980b9"
    ),
    name = "Decomposition Component"
  ) +
  scale_y_continuous(
    labels = function(x) paste0(x, " pp"),
    limits = c(-8.5, 3.5),
    breaks = seq(-8, 3, by = 2)
  ) +
  labs(
    title = "Resolving the Paradox: Demographic Decomposition of U.S. LFPR (2000–2024)",
    subtitle = "Accounting decomposition of the -4.19 pp drop (Kitagawa-Oaxaca-Blinder midpoint): Population aging explains 112% of the aggregate decline",
    x = "Age Bracket",
    y = "Contribution to Aggregate LFPR Change (Percentage Points)",
    caption = "Source: IPUMS CPS Microdata (March 2000 vs. March 2024, WTFINL weights). Note: This shift-share accounting decomposition quantifies demographic vs. within-group rate contributions;\nit does not isolate causal effects of aging. Midpoint formula: Delta LFPR = Sum p_bar * Delta omega + Sum omega_bar * Delta p."
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 13.5, color = "#1a252f"),
    plot.subtitle = element_text(color = "#555555", size = 10, margin = margin(b = 10)),
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.caption = element_text(color = "#666666", size = 8.5, margin = margin(t = 12))
  ) +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE))

ggsave(
  filename = here("results", "figures", "fig3_shift_share_decomposition.png"),
  plot = fig3_shift_share,
  width = 9.5, height = 6.2, dpi = 300
)

cat("All 3 non-redundant figures successfully created and saved in results/figures/!\n")
cat("Pipeline execution complete.\n")
