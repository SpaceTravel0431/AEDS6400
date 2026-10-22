# ==============================================================================
# Script: 02_clean_and_visualize.R
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Topic:  Data Cleaning, Economic Transformations, and Visualizations
# Source: Federal Reserve Bank of St. Louis (FRED)
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(scales)
  library(zoo)
  library(patchwork)
  library(ggrepel)
})

cat("==============================================================================\n")
cat("Starting Macroeconomic Cleaning & Visualization Pipeline...\n")
cat("==============================================================================\n")

# 1. Directory Setup
base_dir <- if (dir.exists("data")) "." else if (dir.exists(here("BlogPost4", "data"))) here("BlogPost4") else if (dir.exists(here("4", "data"))) here("4") else here()
raw_dir     <- file.path(base_dir, "data", "raw")
derived_dir <- file.path(base_dir, "data", "derived")
fig_dir     <- file.path(base_dir, "results", "figures")
tbl_dir     <- file.path(base_dir, "results", "tables")

dir.create(derived_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tbl_dir, recursive = TRUE, showWarnings = FALSE)

# 2. Load Raw Series
cat("Loading raw datasets from data/raw/...\n")
unrate   <- read_csv(file.path(raw_dir, "fred_unrate.csv"), show_col_types = FALSE)
cpiaucsl <- read_csv(file.path(raw_dir, "fred_cpiaucsl.csv"), show_col_types = FALSE)
cpilfesl <- read_csv(file.path(raw_dir, "fred_cpilfesl.csv"), show_col_types = FALSE)
nrou     <- read_csv(file.path(raw_dir, "fred_nrou.csv"), show_col_types = FALSE)
usrec    <- read_csv(file.path(raw_dir, "fred_usrec.csv"), show_col_types = FALSE)

# 3. Date Harmonization & Natural Rate Interpolation
# CBO NROU is quarterly. We interpolate it to monthly dates using zoo::na.approx.
all_dates <- seq(min(unrate$date), max(unrate$date), by = "month")
nrou_monthly <- tibble(date = all_dates) |>
  left_join(nrou, by = "date") |>
  arrange(date) |>
  mutate(NROU = zoo::na.approx(NROU, date, rule = 2))

# 4. Master Merge
macro_df <- tibble(date = all_dates) |>
  left_join(unrate, by = "date") |>
  left_join(cpiaucsl, by = "date") |>
  left_join(cpilfesl, by = "date") |>
  left_join(nrou_monthly, by = "date") |>
  left_join(usrec, by = "date") |>
  arrange(date)

# 5. Economically Meaningful Transformations
# - Year-over-Year Percentage Inflation: ((CPI_t - CPI_{t-12}) / CPI_{t-12}) * 100
# - Core Inflation (excluding food and energy)
# - Labor Market Slack (Unemployment Gap = UNRATE - NROU)
# - Inflation Acceleration (Change in Inflation Rate = pi_t - pi_{t-12})
macro_clean <- macro_df |>
  mutate(
    inflation_headline = (CPIAUCSL / lag(CPIAUCSL, 12) - 1) * 100,
    inflation_core     = (CPILFESL / lag(CPILFESL, 12) - 1) * 100,
    unemp_gap          = UNRATE - NROU,
    inflation_accel    = inflation_headline - lag(inflation_headline, 12),
    core_accel         = inflation_core - lag(inflation_core, 12)
  ) |>
  filter(date >= as.Date("1960-01-01") & date <= as.Date("2024-08-01")) |>
  mutate(
    era = case_when(
      date < as.Date("1970-01-01") ~ "1960–1969: Classic Phillips Curve",
      date < as.Date("1984-01-01") ~ "1970–1983: Stagflation & Volcker Tightening",
      date < as.Date("2008-01-01") ~ "1984–2007: The Great Moderation",
      date < as.Date("2020-01-01") ~ "2008–2019: Post-GFC & Flat Curve",
      TRUE                         ~ "2020–2024: Pandemic Shock & Disinflation"
    ),
    era = factor(era, levels = c(
      "1960–1969: Classic Phillips Curve",
      "1970–1983: Stagflation & Volcker Tightening",
      "1984–2007: The Great Moderation",
      "2008–2019: Post-GFC & Flat Curve",
      "2020–2024: Pandemic Shock & Disinflation"
    ))
  )

# Save derived clean dataset
derived_file <- file.path(derived_dir, "macro_clean.csv")
write_csv(macro_clean, derived_file)
cat(sprintf("Derived dataset saved to %s (%d rows, %d columns)\n", 
            derived_file, nrow(macro_clean), ncol(macro_clean)))

# 6. Export Summary Tables
cat("Generating summary and econometric tables...\n")

# Table 1: Summary Statistics by Era
tbl_summary <- macro_clean |>
  group_by(era) |>
  summarize(
    `Months (N)`        = n(),
    `Unemployment Mean` = mean(UNRATE, na.rm = TRUE),
    `Unemployment SD`   = sd(UNRATE, na.rm = TRUE),
    `Inflation Mean`    = mean(inflation_headline, na.rm = TRUE),
    `Inflation SD`      = sd(inflation_headline, na.rm = TRUE),
    `Core Infl Mean`    = mean(inflation_core, na.rm = TRUE),
    `Core Infl SD`      = sd(inflation_core, na.rm = TRUE),
    `Slack Gap Mean`    = mean(unemp_gap, na.rm = TRUE),
    .groups = "drop"
  )
write_csv(tbl_summary, file.path(tbl_dir, "tbl_macro_summary_by_era.csv"))

# Table 2: Phillips Curve Regressions by Era (Naive vs. Expectations-Augmented)
fit_regressions <- function(df, era_label) {
  # Naive model: pi_t = a + b * u_t
  m_naive <- lm(inflation_headline ~ UNRATE, data = df)
  s_naive <- summary(m_naive)
  
  # Accelerationist model: Delta pi_t = a + b * (u_t - u_t^*)
  m_accel <- lm(inflation_accel ~ unemp_gap, data = df)
  s_accel <- summary(m_accel)
  
  tibble(
    Era                 = era_label,
    `Naive Slope (b)`   = coef(m_naive)["UNRATE"],
    `Naive StdErr`      = coef(s_naive)["UNRATE", "Std. Error"],
    `Naive R2`          = s_naive$r.squared,
    `Naive p-value`     = coef(s_naive)["UNRATE", "Pr(>|t|)"],
    `Accel Slope (b)`   = coef(m_accel)["unemp_gap"],
    `Accel StdErr`      = coef(s_accel)["unemp_gap", "Std. Error"],
    `Accel R2`          = s_accel$r.squared,
    `Accel p-value`     = coef(s_accel)["unemp_gap", "Pr(>|t|)"]
  )
}

reg_by_era <- macro_clean |>
  group_split(era) |>
  lapply(function(sub) fit_regressions(sub, as.character(sub$era[1]))) |>
  bind_rows()

reg_full <- fit_regressions(macro_clean, "Full Sample (1960–2024)")
tbl_regressions <- bind_rows(reg_by_era, reg_full)
write_csv(tbl_regressions, file.path(tbl_dir, "tbl_phillips_curve_regressions.csv"))

cat("Summary tables saved to results/tables/.\n")

# 7. Helper: Compute Recession Spans for geom_rect
recession_spans <- macro_clean |>
  mutate(
    rec_change = USREC != lag(USREC, default = 0),
    rec_group  = cumsum(rec_change)
  ) |>
  filter(USREC == 1) |>
  group_by(rec_group) |>
  summarize(
    xmin = min(date),
    xmax = seq(max(date), by = "1 month", length.out = 2)[2],
    .groups = "drop"
  )

# Modern, clean publication theme
theme_blog <- function() {
  theme_minimal(base_size = 11, base_family = "sans") +
    theme(
      plot.title         = element_text(face = "bold", size = 13, color = "#111827", margin = margin(b = 4)),
      plot.subtitle      = element_text(size = 9.5, color = "#4B5563", margin = margin(b = 10)),
      plot.caption       = element_text(size = 8, color = "#6B7280", hjust = 0, margin = margin(t = 8)),
      axis.title         = element_text(size = 9.5, face = "bold", color = "#374151"),
      axis.text          = element_text(size = 8.5, color = "#4B5563"),
      panel.grid.minor   = element_blank(),
      panel.grid.major   = element_line(color = "#E5E7EB", linewidth = 0.5),
      strip.background   = element_rect(fill = "#F3F4F6", color = NA),
      strip.text         = element_text(face = "bold", size = 9, color = "#1F2937"),
      legend.position    = "bottom",
      legend.title       = element_text(face = "bold", size = 8.5),
      legend.text        = element_text(size = 8),
      plot.background    = element_rect(fill = "#FFFFFF", color = NA),
      panel.background   = element_rect(fill = "#FFFFFF", color = NA)
    )
}

# ==============================================================================
# 8. Visualization 1: Historical Timeline with NBER Recessions
# ==============================================================================
cat("Generating Figure 1: 75-Year Macroeconomic Timeline...\n")

p1_infl <- ggplot() +
  geom_rect(
    data = recession_spans,
    aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
    fill = "#D1D5DB", alpha = 0.5
  ) +
  geom_hline(yintercept = 2.0, linetype = "dashed", color = "#4B5563", linewidth = 0.6) +
  geom_line(data = macro_clean, aes(x = date, y = inflation_headline, color = "Headline CPI (YoY %)"), linewidth = 0.8) +
  geom_line(data = macro_clean, aes(x = date, y = inflation_core, color = "Core CPI (YoY %)"), linewidth = 0.75, linetype = "solid") +
  annotate("text", x = as.Date("1974-06-01"), y = 13.5, label = "1973 Oil Embargo\n(Stagflation)", size = 2.8, color = "#991B1B", fontface = "bold") +
  annotate("text", x = as.Date("1980-06-01"), y = 16.0, label = "1979 Oil Shock &\nVolcker Hike", size = 2.8, color = "#991B1B", fontface = "bold") +
  annotate("text", x = as.Date("2014-01-01"), y = 4.5, label = "Fed 2% Target", size = 2.7, color = "#4B5563") +
  annotate("text", x = as.Date("2022-06-01"), y = 11.2, label = "June 2022 Peak\n(9.1% Headline)", size = 2.8, color = "#991B1B", fontface = "bold") +
  scale_color_manual(
    name = "Inflation Metric:",
    values = c("Headline CPI (YoY %)" = "#DC2626", "Core CPI (YoY %)" = "#2563EB")
  ) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), breaks = seq(-2, 16, 2)) +
  scale_x_date(breaks = seq(as.Date("1960-01-01"), as.Date("2025-01-01"), by = "10 years"), date_labels = "%Y") +
  labs(
    title = "Figure 1: Evolution of U.S. Inflation and Unemployment (1960–2024)",
    subtitle = "Panel A: Headline CPI, Core CPI (YoY % Change), and the 2% Inflation Anchor",
    x = NULL,
    y = "Year-over-Year Rate (%)"
  ) +
  theme_blog() +
  theme(axis.text.x = element_blank())

p1_unemp <- ggplot() +
  geom_rect(
    data = recession_spans,
    aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf),
    fill = "#D1D5DB", alpha = 0.5
  ) +
  geom_line(data = macro_clean, aes(x = date, y = UNRATE, color = "Civilian Unemployment Rate (U-3)"), linewidth = 0.85) +
  geom_line(data = macro_clean, aes(x = date, y = NROU, color = "CBO Natural Rate (NAIRU)"), linewidth = 0.75, linetype = "dashed") +
  annotate("text", x = as.Date("1982-11-01"), y = 12.0, label = "1982 Recession Peak (10.8%)", size = 2.8, color = "#1E3A8A", fontface = "bold") +
  annotate("text", x = as.Date("2009-10-01"), y = 11.5, label = "Great Recession Peak (10.0%)", size = 2.8, color = "#1E3A8A", fontface = "bold") +
  annotate("text", x = as.Date("2020-04-01"), y = 15.5, label = "COVID Shock (14.8%)", size = 2.8, color = "#1E3A8A", fontface = "bold") +
  scale_color_manual(
    name = "Labor Metric:",
    values = c("Civilian Unemployment Rate (U-3)" = "#1E3A8A", "CBO Natural Rate (NAIRU)" = "#4B5563")
  ) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), breaks = seq(2, 16, 2)) +
  scale_x_date(breaks = seq(as.Date("1960-01-01"), as.Date("2025-01-01"), by = "10 years"), date_labels = "%Y") +
  labs(
    subtitle = "Panel B: Civilian Unemployment Rate vs. Natural Rate of Unemployment (NAIRU)",
    caption = "Data Sources: BLS, CBO, and NBER via FRED (Series: UNRATE, CPIAUCSL, CPILFESL, NROU, USREC). Shaded bars denote NBER recessions.",
    x = "Year",
    y = "Unemployment Rate (%)"
  ) +
  theme_blog()

fig1 <- p1_infl / p1_unemp + plot_layout(heights = c(1, 1))

ggsave(
  filename = file.path(fig_dir, "fig1_macro_historical_timeline.png"),
  plot = fig1,
  width = 9.5,
  height = 8.5,
  dpi = 300
)

# ==============================================================================
# 9. Visualization 2: The Phillips Curve Across Five Eras (Faceted Phase-Space)
# ==============================================================================
cat("Generating Figure 2: The Phillips Curve Across Five Eras...\n")

# Prepare regression labels per facet
reg_labels <- reg_by_era |>
  mutate(
    era = factor(Era, levels = levels(macro_clean$era)),
    label_txt = sprintf("Slope: %.2f (SE: %.2f)\nR² = %.2f (p = %.3f)", 
                        `Naive Slope (b)`, `Naive StdErr`, `Naive R2`, `Naive p-value`),
    x_pos = 9.2,
    y_pos = case_when(
      grepl("1970", Era) ~ 13.0,
      grepl("2020", Era) ~ 12.0,
      TRUE               ~ 9.5
    )
  )

fig2 <- ggplot(macro_clean, aes(x = UNRATE, y = inflation_headline)) +
  geom_path(aes(color = era), alpha = 0.35, linewidth = 0.45,
            arrow = arrow(length = unit(0.08, "cm"), type = "open", ends = "last")) +
  geom_point(aes(color = era), alpha = 0.65, size = 1.6) +
  geom_smooth(method = "lm", formula = y ~ x, color = "#111827", linewidth = 0.8, se = TRUE, fill = "#9CA3AF", alpha = 0.25) +
  geom_text(data = reg_labels, aes(x = x_pos, y = y_pos, label = label_txt),
            size = 2.7, hjust = 1, vjust = 1, fontface = "italic", color = "#1F2937", inherit.aes = FALSE) +
  facet_wrap(~ era, scales = "free_y", ncol = 3) +
  scale_color_manual(
    values = c(
      "1960–1969: Classic Phillips Curve"           = "#D97706",
      "1970–1983: Stagflation & Volcker Tightening" = "#DC2626",
      "1984–2007: The Great Moderation"             = "#059669",
      "2008–2019: Post-GFC & Flat Curve"            = "#2563EB",
      "2020–2024: Pandemic Shock & Disinflation"    = "#7C3AED"
    )
  ) +
  scale_x_continuous(breaks = seq(2, 14, 2), limits = c(2.5, 15)) +
  labs(
    title = "Figure 2: The Evolving Phillips Curve Across Five Macroeconomic Regimes",
    subtitle = "Phase-space plots of Unemployment Rate (%) vs. YoY CPI Inflation (%), showing regression slopes and business cycle trajectories.",
    x = "Civilian Unemployment Rate (%)",
    y = "Headline CPI Inflation (YoY % Change)",
    caption = "Data: FRED (BLS series UNRATE and CPIAUCSL). Fitted lines show OLS bivariate regressions with 95% confidence intervals.\nArrows indicate chronological sequence within each era."
  ) +
  theme_blog() +
  theme(legend.position = "none")

ggsave(
  filename = file.path(fig_dir, "fig2_phillips_curve_by_era.png"),
  plot = fig2,
  width = 10,
  height = 6.8,
  dpi = 300
)

# ==============================================================================
# 10. Visualization 3: Expectations-Augmented Curve & Pandemic Disinflation
# ==============================================================================
cat("Generating Figure 3: Modern Expectations-Augmented Curve & Pandemic Puzzle...\n")

# Panel A: Slack (u - u*) vs Inflation Acceleration (Delta pi)
p3_panelA <- ggplot(macro_clean, aes(x = unemp_gap, y = inflation_accel)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#9CA3AF") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#9CA3AF") +
  geom_point(aes(color = era), alpha = 0.5, size = 1.3) +
  geom_smooth(method = "lm", formula = y ~ x, color = "#111827", linewidth = 0.85, se = TRUE) +
  annotate("text", x = -2.5, y = 7, label = "Overheated Labor Market (u < u*)\n-> Accelerating Inflation", 
           size = 2.7, fontface = "italic", color = "#991B1B", hjust = 0) +
  annotate("text", x = 6.8, y = -6.5, label = "Labor Market Slack (u > u*)\n-> Decelerating Inflation", 
           size = 2.7, fontface = "italic", color = "#1E40AF", hjust = 0.5) +
  scale_color_manual(
    name = "Macroeconomic Regime:",
    values = c(
      "1960–1969: Classic Phillips Curve"           = "#D97706",
      "1970–1983: Stagflation & Volcker Tightening" = "#DC2626",
      "1984–2007: The Great Moderation"             = "#059669",
      "2008–2019: Post-GFC & Flat Curve"            = "#2563EB",
      "2020–2024: Pandemic Shock & Disinflation"    = "#7C3AED"
    )
  ) +
  labs(
    title = "Figure 3: Modern Macroeconomic Dynamics & The Pandemic Recovery Puzzle",
    subtitle = "Panel A: The Expectations-Augmented Accelerationist Phillips Curve (1960–2024)",
    x = "Labor Market Slack: Unemployment Gap (u - u*, %)",
    y = "Inflation Acceleration: Delta pi (pi_t - pi_{t-12}, pp)"
  ) +
  theme_blog() +
  theme(legend.position = "none")

# Panel B: COVID-19 Era Trajectory (Jan 2020 to Aug 2024)
covid_df <- macro_clean |>
  filter(date >= as.Date("2020-01-01")) |>
  arrange(date)

# Key milestones for labeling (positioned with dedicated offsets to avoid overlapping points/trajectories)
covid_milestones <- covid_df |>
  filter(date %in% as.Date(c("2020-01-01", "2020-04-01", "2021-04-01", "2022-06-01", "2023-06-01", "2024-08-01"))) |>
  mutate(
    milestone_label = case_when(
      date == as.Date("2020-01-01") ~ "Jan 2020 Pre-COVID\n(u=3.6%, pi=2.5%)",
      date == as.Date("2020-04-01") ~ "Apr 2020 Lockdown Peak\n(u=14.8%, pi=0.3%)",
      date == as.Date("2021-04-01") ~ "Apr 2021 Reopening\n(u=6.1%, pi=4.2%)",
      date == as.Date("2022-06-01") ~ "Jun 2022 Inflation Peak\n(u=3.6%, pi=9.1%)",
      date == as.Date("2023-06-01") ~ "Jun 2023 Disinflation\n(u=3.6%, pi=3.0%)",
      date == as.Date("2024-08-01") ~ "Aug 2024 \"Soft Landing\"\n(u=4.2%, pi=2.5%)"
    ),
    nx = case_when(
      date == as.Date("2020-01-01") ~ -1.5,
      date == as.Date("2023-06-01") ~ -1.5,
      date == as.Date("2024-08-01") ~ 3.8,
      date == as.Date("2021-04-01") ~ 1.5,
      date == as.Date("2022-06-01") ~ 0.0,
      date == as.Date("2020-04-01") ~ -1.5
    ),
    ny = case_when(
      date == as.Date("2020-01-01") ~ -1.5,
      date == as.Date("2023-06-01") ~ 1.2,
      date == as.Date("2024-08-01") ~ -0.3,
      date == as.Date("2021-04-01") ~ 1.1,
      date == as.Date("2022-06-01") ~ 1.3,
      date == as.Date("2020-04-01") ~ 1.1
    )
  )

p3_panelB <- ggplot(covid_df, aes(x = UNRATE, y = inflation_headline)) +
  geom_path(color = "#7C3AED", linewidth = 0.9, alpha = 0.7,
            arrow = arrow(length = unit(0.18, "cm"), type = "closed")) +
  geom_point(color = "#5B21B6", size = 2.2) +
  geom_point(data = covid_milestones, color = "#DC2626", size = 3.2) +
  geom_label_repel(
    data = covid_milestones,
    aes(x = UNRATE, y = inflation_headline, label = milestone_label),
    nudge_x = covid_milestones$nx,
    nudge_y = covid_milestones$ny,
    size = 2.6, fontface = "bold", color = "#1F2937", lineheight = 0.95,
    fill = alpha("white", 0.92),
    label.padding = unit(0.2, "lines"),
    label.size = 0.25,
    min.segment.length = 0,
    segment.color = "#374151",
    segment.size = 0.45
  ) +
  scale_x_continuous(breaks = seq(2, 16, 2), limits = c(1.0, 16.5)) +
  scale_y_continuous(breaks = seq(0, 10, 2), limits = c(-0.8, 11)) +
  labs(
    subtitle = "Panel B: Pandemic Shock & The 'Immaculate Disinflation' Trajectory (2020–2024)",
    caption = "Data Source: BLS via FRED. Panel A tests Delta pi_t = alpha + beta(u_t - u_t^*). Panel B shows the counter-clockwise loop during COVID-19.",
    x = "Civilian Unemployment Rate (%)",
    y = "Headline CPI Inflation (YoY % Change)"
  ) +
  theme_blog()

fig3 <- p3_panelA / p3_panelB + plot_layout(heights = c(1, 1.15))

ggsave(
  filename = file.path(fig_dir, "fig3_expectations_augmented_slack.png"),
  plot = fig3,
  width = 9.5,
  height = 8.5,
  dpi = 300
)

cat("==============================================================================\n")
cat("Figures successfully exported to results/figures/:\n")
cat(" - fig1_macro_historical_timeline.png\n")
cat(" - fig2_phillips_curve_by_era.png\n")
cat(" - fig3_expectations_augmented_slack.png\n")
cat("Pipeline completed successfully!\n")
cat("==============================================================================\n")
