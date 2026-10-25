# ==============================================================================
# 03_build_visualizations.R
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Blog Post 7: Interactive Data Visualization with Plotly
# Topic: Interactive Plotly Visualizations (View 1 & View 2) and Static Fallbacks
# ==============================================================================

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(plotly)
  library(htmlwidgets)
  library(scales)
  library(ggrepel)
})

cat("==============================================================================\n")
cat("Building Plotly Visualizations and Publication Fallbacks in R...\n")
cat("==============================================================================\n")

base_dir <- if (dir.exists("data")) "." else if (dir.exists("7/data")) "7" else "."
proc_dir <- file.path(base_dir, "data", "processed")
fig_dir <- file.path(base_dir, "results", "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Load Cleaned Panels (filtering monthly data to research period 2019-2024)
monthly_df <- read_csv(file.path(proc_dir, "state_labor_monthly_panel.csv"), show_col_types = FALSE) %>%
  mutate(date = as.Date(date)) %>%
  filter(date <= as.Date("2024-12-01"))
annual_df <- read_csv(file.path(proc_dir, "state_labor_annual_panel.csv"), show_col_types = FALSE)

# Colors for Clusters
cluster_colors <- c(
  "Tourism / Leisure" = "#D95F02",       # Vivid Orange
  "Tech & Finance" = "#7570B3",          # Purple
  "Energy & Manufacturing" = "#1B9E77",  # Teal/Green
  "Sunbelt / High Inflow" = "#E7298A"    # Pink/Magenta
)

# ==============================================================================
# VIEW 1: Interactive Time Series with State Selector Dropdown
# ==============================================================================
cat("\nBuilding View 1: Time Series with Dropdown Selector...\n")

states_list <- c("All Highlights", "NV", "TX", "NY", "FL", "CA", "WA", "OH", "PA", "AZ", "GA", "CO", "NC", "VA", "HI")
highlight_states <- c("NV", "TX", "NY", "FL")

p1 <- plot_ly()

# Trace 0: National Benchmark (Always visible)
us_data <- monthly_df %>% filter(state == "US")
p1 <- p1 %>% add_lines(
  data = us_data,
  x = ~date,
  y = ~emp_index,
  name = "U.S. National Average",
  line = list(color = "#000000", width = 3, dash = "dash"),
  hovertemplate = paste0(
    "<b>U.S. National Average</b><br>",
    "Date: %{x|%Y-%m}<br>",
    "Employment Index: %{y:.1f}<br>",
    "<extra></extra>"
  )
)

# Highlight state distinct colors (Problem 12)
highlight_colors <- c(
  "NV" = "#D95F02", # Orange (Tourism)
  "TX" = "#1B9E77", # Green (Energy & Manufacturing)
  "NY" = "#7570B3", # Purple (Tech & Finance)
  "FL" = "#E7298A"  # Pink/Magenta (Sunbelt / High Inflow)
)

# Traces 1..14: Each state
all_states <- setdiff(unique(monthly_df$state), "US")

for (st in all_states) {
  st_data <- monthly_df %>% filter(state == st)
  st_name <- unique(st_data$state_name)
  st_clust <- unique(st_data$cluster)
  col <- if (st %in% names(highlight_colors)) highlight_colors[st] else cluster_colors[st_clust]
  if (is.na(col)) col <- "#2b5c8f"
  
  is_default <- st %in% highlight_states
  
  p1 <- p1 %>% add_lines(
    data = st_data,
    x = ~date,
    y = ~emp_index,
    name = paste0(st, " (", st_name, ")"),
    line = list(color = col, width = if (is_default) 2.4 else 1.5),
    visible = is_default,
    hovertemplate = paste0(
      "<b>", st_name, " (", st, ")</b><br>",
      "Cluster: ", st_clust, "<br>",
      "Date: %{x|%Y-%m}<br>",
      "Employment Index: <b>%{y:.1f}</b> (2019=100)<br>",
      "Hourly Wage: $%{customdata[0]:.2f}<br>",
      "Unemployment Rate: %{customdata[1]:.1f}%<br>",
      "YoY Job Growth: %{customdata[2]:+.1f}%<br>",
      "<extra></extra>"
    ),
    customdata = ~mapply(list, wage, ur, emp_yoy, SIMPLIFY = FALSE)
  )
}

# Build Dropdown Menu Buttons (Problem 11: baseline is now a layout shape, so no trailing FALSE trace)
buttons_view1 <- list(
  list(
    method = "update",
    args = list(list(visible = c(TRUE, all_states %in% highlight_states))),
    label = "Contrast Set (NV, TX, NY, FL)"
  ),
  list(
    method = "update",
    args = list(list(visible = c(TRUE, rep(TRUE, length(all_states))))),
    label = "Show All 14 States"
  )
)

for (st in all_states) {
  st_idx <- which(all_states == st)
  st_name <- unique(monthly_df$state_name[monthly_df$state == st])
  vis_vec <- c(TRUE, rep(FALSE, length(all_states)))
  vis_vec[1 + st_idx] <- TRUE
  
  buttons_view1 <- append(buttons_view1, list(list(
    method = "update",
    args = list(list(visible = vis_vec)),
    label = paste0("Isolate: ", st, " (", st_name, ")")
  )))
}

p1 <- p1 %>% layout(
  title = list(
    text = "<b>Figure 1: State Employment Recovery Trajectories (2019–2024)</b>",
    x = 0.5,
    xanchor = "center",
    y = 0.98,
    font = list(family = "Arial, sans-serif", size = 16, color = "#011F5B")
  ),
  xaxis = list(
    title = "Date (Monthly)",
    rangeslider = list(visible = TRUE)
  ),
  yaxis = list(
    title = "Total Nonfarm Employment Index (2019 Average = 100)",
    range = c(74, 118),
    autorange = FALSE,
    tickformat = ".0f"
  ),
  shapes = list(
    list(
      type = "line",
      x0 = min(monthly_df$date),
      x1 = max(monthly_df$date),
      y0 = 100,
      y1 = 100,
      line = list(color = "#7f7f7f", width = 1.2, dash = "dot")
    )
  ),
  updatemenus = list(
    list(
      buttons = buttons_view1,
      direction = "down",
      x = 0.0,
      xanchor = "left",
      y = 1.16,
      yanchor = "top",
      bgcolor = "#F4F7FB",
      bordercolor = "#D9E1EA",
      borderwidth = 1
    )
  ),
  annotations = list(
    list(
      x = max(monthly_df$date),
      y = 100,
      text = "2019 Pre-Pandemic Level (100)",
      showarrow = FALSE,
      xanchor = "right",
      yanchor = "bottom",
      font = list(size = 10, color = "#7f7f7f")
    )
  ),
  hovermode = "closest",
  margin = list(b = 130, t = 80, l = 60, r = 20),
  legend = list(orientation = "h", x = 0.5, xanchor = "center", y = -0.35, yanchor = "top")
) %>% config(displayModeBar = FALSE)

# Save Interactive HTML Widget
saveWidget(p1, file = file.path(fig_dir, "view1_timeseries_interactive.html"), selfcontained = TRUE)
cat("Saved View 1 interactive HTML widget.\n")

# Static Fallback for View 1 using ggplot2
p1_static <- ggplot(
  monthly_df %>% filter(state %in% c("US", highlight_states)),
  aes(x = date, y = emp_index, color = state, linewidth = (state == "US"), linetype = (state == "US"))
) +
  geom_hline(yintercept = 100, linetype = "dotted", color = "gray50", linewidth = 0.7) +
  geom_line() +
  scale_color_manual(
    values = c("US" = "black", "NV" = "#D95F02", "TX" = "#1B9E77", "NY" = "#7570B3", "FL" = "#E7298A"),
    labels = c("US" = "U.S. National", "NV" = "Nevada (Tourism)", "TX" = "Texas (Energy/Pop)", "NY" = "New York (Finance/Metro)", "FL" = "Florida (Inflow/Tourism)")
  ) +
  scale_linewidth_manual(values = c("FALSE" = 1.0, "TRUE" = 1.3), guide = "none") +
  scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
  labs(
    title = "Figure 1: State Employment Recovery Divergence (2019–2024)",
    subtitle = "Monthly Nonfarm Payroll Index (2019 Average = 100). Dotted Line = Pre-Pandemic Baseline.",
    x = "Date",
    y = "Employment Index (2019 = 100)",
    color = "Entity",
    caption = "Source: U.S. Bureau of Labor Statistics / FRED. Processed by Jingyang Zuo."
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", color = "#011F5B"),
    plot.subtitle = element_text(color = "gray30")
  )

ggsave(file.path(fig_dir, "fig1_timeseries_static_fallback.png"), p1_static, width = 9.5, height = 5.5, dpi = 300)
cat("Saved Figure 1 static PNG fallback.\n")


# ==============================================================================
# VIEW 2: Four-Quadrant Scatterplot with Year Slider (2020–2023)
# ==============================================================================
cat("\nBuilding View 2: Four-Quadrant Scatterplot with Year Animation Slider...\n")

annual_df <- annual_df %>%
  mutate(
    hover_label = paste0(
      "<b>", state, " — ", state_name, "</b><br>",
      "Cluster: ", cluster, "<br>",
      "Year: <b>", year, "</b><br>",
      "Employment Index: <b>", sprintf("%.1f", avg_emp_index), "</b> (2019=100)<br>",
      "Hourly Wage Index: <b>", sprintf("%.1f", avg_wage_index), "</b> (2019=100)<br>",
      "Average Unemployment: ", sprintf("%.1f%%", avg_ur), "<br>",
      "Classification: <i>", quadrant_100, "</i>"
    )
  )

p2 <- plot_ly(
  data = annual_df,
  x = ~avg_emp_index,
  y = ~avg_wage_index,
  color = ~cluster,
  colors = cluster_colors,
  frame = ~year,
  type = "scatter",
  mode = "markers+text",
  text = ~state,
  textposition = "top right",
  textfont = list(family = "Arial, sans-serif", size = 11, color = "#222222"),
  hovertext = ~hover_label,
  hoverinfo = "text",
  marker = list(
    size = 13,
    opacity = 0.85,
    line = list(width = 1.2, color = "#333333")
  )
)

# Configure Layout with Quadrant Crosshairs and Annotations
p2 <- p2 %>% layout(
  title = list(
    text = "<b>Figure 2: The Employment–Wage Recovery Plane Across U.S. States (2020–2023)</b>",
    x = 0.5,
    xanchor = "center",
    y = 0.98,
    font = list(family = "Arial, sans-serif", size = 16, color = "#011F5B")
  ),
  xaxis = list(
    title = list(text = "Employment Recovery Index (2019 Baseline = 100)", standoff = 10),
    range = c(82, 116),
    dtick = 5,
    zeroline = FALSE
  ),
  yaxis = list(
    title = "Average Hourly Wage Index (2019 Baseline = 100)",
    range = c(93, 128),
    dtick = 5,
    zeroline = FALSE
  ),
  shapes = list(
    # Vertical line X=100
    list(type = "line", x0 = 100, x1 = 100, y0 = 93, y1 = 128, line = list(color = "#990000", width = 1.5, dash = "dash")),
    # Horizontal line Y=100
    list(type = "line", x0 = 82, x1 = 116, y0 = 100, y1 = 100, line = list(color = "#990000", width = 1.5, dash = "dash"))
  ),
  annotations = list(
    list(x = 91, y = 126.5, text = "<b>Top-Left: Wage-Led Recovery</b><br><i>(Wage > 100, Emp < 100)</i>", showarrow = FALSE, font = list(size = 10, color = "#7570B3"), xanchor = "center", yanchor = "top", align = "center"),
    list(x = 108, y = 126.5, text = "<b>Top-Right: Dual Recovery</b><br><i>(Wage > 100, Emp > 100)</i>", showarrow = FALSE, font = list(size = 10, color = "#1B9E77"), xanchor = "center", yanchor = "top", align = "center"),
    list(x = 108, y = 97.5, text = "<b>Bottom-Right: Employment-Led</b><br><i>(Wage <= 100, Emp > 100)</i>", showarrow = FALSE, font = list(size = 10, color = "#D95F02"), xanchor = "center", yanchor = "top", align = "center"),
    list(x = 91, y = 97.5, text = "<b>Bottom-Left: Dual Lagging</b><br><i>(Wage <= 100, Emp <= 100)</i>", showarrow = FALSE, font = list(size = 10, color = "#E7298A"), xanchor = "center", yanchor = "top", align = "center")
  ),
  margin = list(b = 165, t = 80, l = 60, r = 20),
  legend = list(orientation = "h", x = 0.5, xanchor = "center", y = -0.42, yanchor = "top")
) %>% config(displayModeBar = FALSE)

saveWidget(p2, file = file.path(fig_dir, "view2_quadrant_scatter_interactive.html"), selfcontained = TRUE)
cat("Saved View 2 interactive HTML widget.\n")

# Static Multi-Panel Fallback for View 2 (2020 vs 2021 vs 2022 vs 2023)
p2_static <- ggplot(annual_df, aes(x = avg_emp_index, y = avg_wage_index, color = cluster)) +
  geom_vline(xintercept = 100, linetype = "dashed", color = "#990000", linewidth = 0.6) +
  geom_hline(yintercept = 100, linetype = "dashed", color = "#990000", linewidth = 0.6) +
  geom_point(size = 3.5, alpha = 0.85) +
  geom_text_repel(aes(label = state), size = 3.2, max.overlaps = 15, fontface = "bold") +
  scale_color_manual(values = cluster_colors) +
  facet_wrap(~ year, ncol = 2) +
  labs(
    title = "Figure 2: State Migration Across the Employment–Wage Recovery Plane (2020–2023)",
    subtitle = "Annual Average Indices (2019 = 100). Dashed Red Lines = Pre-Pandemic Baseline (100).",
    x = "Employment Recovery Index (2019 = 100)",
    y = "Average Hourly Wage Index (2019 = 100)",
    color = "Industry Cluster",
    caption = "Source: U.S. Bureau of Labor Statistics / FRED. Static multi-year facet fallback for Figure 2."
  ) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", color = "#011F5B"),
    plot.subtitle = element_text(color = "gray30"),
    strip.text = element_text(face = "bold", size = 12, color = "#011F5B")
  )

ggsave(file.path(fig_dir, "fig2_quadrant_static_fallback.png"), p2_static, width = 10, height = 7.5, dpi = 300)
cat("Saved Figure 2 static PNG fallback.\n")

cat("\n==============================================================================\n")
cat("Visualizations Complete! Interactive and Static Assets Generated.\n")
cat("==============================================================================\n")
