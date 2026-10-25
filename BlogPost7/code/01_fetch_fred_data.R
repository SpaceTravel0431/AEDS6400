# ==============================================================================
# 01_fetch_fred_data.R
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Blog Post 7: Interactive Data Visualization with Plotly
# Topic: Programmatic Acquisition of State & National Labor Market Series from FRED
# ==============================================================================

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
  library(jsonlite)
})

cat("==============================================================================\n")
cat("Starting FRED Labor Market Data Acquisition in R...\n")
cat("==============================================================================\n")

# 1. Directory Setup
base_dir <- if (dir.exists("data")) "." else if (dir.exists("7/data")) "7" else "."
raw_dir <- file.path(base_dir, "data", "raw")
dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)

# 2. Read API Key from ~/.Renviron
readRenviron(file.path(Sys.getenv("HOME"), ".Renviron"))
api_key <- Sys.getenv("FRED_API_KEY")

# 3. Define Representative States across Economic Clusters
states_meta <- tibble(
  state = c("NV", "FL", "HI", "CA", "NY", "WA", "TX", "OH", "PA", "AZ", "GA", "CO", "NC", "VA"),
  state_name = c("Nevada", "Florida", "Hawaii", "California", "New York", "Washington",
                 "Texas", "Ohio", "Pennsylvania", "Arizona", "Georgia", "Colorado",
                 "North Carolina", "Virginia"),
  fips = c("32", "12", "15", "06", "36", "53", "48", "39", "42", "04", "13", "08", "37", "51"),
  cluster = c(
    rep("Tourism / Leisure", 3),
    rep("Tech & Finance", 3),
    rep("Energy & Manufacturing", 3),
    rep("Sunbelt / High Inflow", 5)
  )
)

# Check if complete cached datasets already exist across all required series
required_raw_files <- c(
  file.path(raw_dir, "PAYEMS.csv"),
  file.path(raw_dir, "UNRATE.csv"),
  file.path(raw_dir, "CES0500000003.csv"),
  file.path(raw_dir, "states_metadata.csv"),
  file.path(raw_dir, sprintf("%sNA.csv", states_meta$state)),
  file.path(raw_dir, sprintf("%sUR.csv", states_meta$state)),
  file.path(raw_dir, sprintf("SMU%s000000500000003.csv", states_meta$fips))
)

all_cached <- all(file.exists(required_raw_files))
missing_raw <- required_raw_files[!file.exists(required_raw_files)]

if (nchar(api_key) == 0) {
  if (all_cached) {
    cat(sprintf("[NOTICE] FRED_API_KEY not found in ~/.Renviron, but all %d raw datasets already exist in data/raw/.\n", length(required_raw_files)))
    cat("         Offline replication mode active. Skipping live API fetch.\n")
    quit(save = "no", status = 0)
  } else {
    stop(sprintf("FRED_API_KEY not found in ~/.Renviron and %d raw dataset(s) are missing (e.g., %s).\nPlease configure FRED_API_KEY to download fresh data, or run scripts 02 and 03 for offline analysis.",
                 length(missing_raw), paste(basename(head(missing_raw, 3)), collapse = ", ")))
  }
}
cat("API Key successfully loaded from ~/.Renviron.\n")

# 4. Define Helper Function to Download via FRED REST API
fetch_fred_series <- function(series_id, api_key, dest_path) {
  if (file.exists(dest_path) && file.info(dest_path)$size > 100) {
    cat(sprintf("  [CACHE] %-24s already exists.\n", series_id))
    return(TRUE)
  }
  
  url <- sprintf(
    "https://api.stlouisfed.org/fred/series/observations?series_id=%s&api_key=%s&file_type=json",
    series_id, api_key
  )
  
  tryCatch({
    res <- fromJSON(url)
    obs <- res$observations
    if (!is.null(obs) && nrow(obs) > 0) {
      clean_df <- obs %>%
        select(date, value) %>%
        filter(value != ".") %>%
        mutate(value = as.numeric(value))
      
      write_csv(clean_df, dest_path)
      cat(sprintf("  [OK]    %-24s (%d observations saved)\n", series_id, nrow(clean_df)))
      Sys.sleep(0.15) # Polite request throttling
      return(TRUE)
    } else {
      cat(sprintf("  [WARN]  %-24s returned no observations.\n", series_id))
      return(FALSE)
    }
  }, error = function(e) {
    cat(sprintf("  [ERROR] %-24s: %s\n", series_id, e$message))
    return(FALSE)
  })
}

# 5. Fetch National Benchmark Series
cat("\n--- 1. Fetching National Benchmark Series ---\n")
national_series <- list(
  US_employment = "PAYEMS",       # All Employees, Total Nonfarm (Thousands, SA)
  US_unemployment = "UNRATE",     # Civilian Unemployment Rate (Percent, SA)
  US_wage = "CES0500000003"       # Average Hourly Earnings of All Employees, Total Private (Dollars/Hour, SA)
)

for (label in names(national_series)) {
  sid <- national_series[[label]]
  dest <- file.path(raw_dir, paste0(sid, ".csv"))
  fetch_fred_series(sid, api_key, dest)
}

# 6. Fetch State Series
cat("\n--- 2. Fetching State-Level Series (14 States) ---\n")
results <- list()

for (i in seq_len(nrow(states_meta))) {
  st <- states_meta$state[i]
  st_name <- states_meta$state_name[i]
  fips <- states_meta$fips[i]
  
  cat(sprintf("\nProcessing %s (%s):\n", st_name, st))
  
  # A. Total Nonfarm Employment ({ST}NA)
  emp_sid <- paste0(st, "NA")
  emp_ok <- fetch_fred_series(emp_sid, api_key, file.path(raw_dir, paste0(emp_sid, ".csv")))
  
  # B. Unemployment Rate ({ST}UR)
  ur_sid <- paste0(st, "UR")
  ur_ok <- fetch_fred_series(ur_sid, api_key, file.path(raw_dir, paste0(ur_sid, ".csv")))
  
  # C. Average Hourly Earnings (Total Private): SMU{FIPS}000000500000003
  wage_sid <- sprintf("SMU%s000000500000003", fips)
  wage_ok <- fetch_fred_series(wage_sid, api_key, file.path(raw_dir, paste0(wage_sid, ".csv")))
  
  results[[st]] <- tibble(
    state = st,
    state_name = st_name,
    emp_ok = emp_ok,
    ur_ok = ur_ok,
    wage_ok = wage_ok
  )
}

summary_df <- bind_rows(results)
write_csv(summary_df, file.path(raw_dir, "acquisition_summary.csv"))
write_csv(states_meta, file.path(raw_dir, "states_metadata.csv"))

cat("\n==============================================================================\n")
cat("FRED Data Acquisition Complete! All series saved to data/raw/\n")
cat("==============================================================================\n")
