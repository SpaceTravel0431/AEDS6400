# ==============================================================================
# Script: 01_acquire_fred_data.R
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Topic:  Macroeconomic Data Acquisition: Inflation & Unemployment Dynamics
# Source: Federal Reserve Bank of St. Louis (FRED)
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(readr)
  library(dplyr)
})

cat("==============================================================================\n")
cat("Starting FRED Macroeconomic Data Acquisition...\n")
cat("==============================================================================\n")

# 1. Directory Setup using here()
base_dir <- if (dir.exists("data")) "." else if (dir.exists(here("BlogPost4", "data"))) here("BlogPost4") else if (dir.exists(here("4", "data"))) here("4") else here()
raw_dir <- file.path(base_dir, "data", "raw")
dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)

# 2. Series Registry & Metadata Specifications
series_specs <- list(
  UNRATE = list(
    id = "UNRATE",
    title = "Civilian Unemployment Rate",
    source = "U.S. Bureau of Labor Statistics (BLS)",
    frequency = "Monthly",
    units = "Percent",
    seasonal_adj = "Seasonally Adjusted",
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
  ),
  CPIAUCSL = list(
    id = "CPIAUCSL",
    title = "Consumer Price Index for All Urban Consumers: All Items",
    source = "U.S. Bureau of Labor Statistics (BLS)",
    frequency = "Monthly",
    units = "Index 1982-1984=100",
    seasonal_adj = "Seasonally Adjusted",
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
  ),
  CPILFESL = list(
    id = "CPILFESL",
    title = "Consumer Price Index for All Urban Consumers: All Items Less Food and Energy (Core CPI)",
    source = "U.S. Bureau of Labor Statistics (BLS)",
    frequency = "Monthly",
    units = "Index 1982-1984=100",
    seasonal_adj = "Seasonally Adjusted",
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPILFESL"
  ),
  NROU = list(
    id = "NROU",
    title = "Noncyclical Rate of Unemployment (Natural Rate of Unemployment / NAIRU)",
    source = "U.S. Congressional Budget Office (CBO)",
    frequency = "Quarterly",
    units = "Percent",
    seasonal_adj = "Not Applicable",
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NROU"
  ),
  USREC = list(
    id = "USREC",
    title = "NBER based Recession Indicators for the United States",
    source = "National Bureau of Economic Research (NBER)",
    frequency = "Monthly",
    units = "+1 or 0 Indicator",
    seasonal_adj = "Not Applicable",
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC"
  )
)

metadata_records <- list()

# 3. Fetch each series and write to data/raw/
for (s_id in names(series_specs)) {
  spec <- series_specs[[s_id]]
  cat(sprintf("Fetching series: %-10s (%s)...\n", spec$id, spec$title))
  
  # Programmatic fetch directly from FRED endpoint
  df <- tryCatch({
    readr::read_csv(spec$url, show_col_types = FALSE)
  }, error = function(e) {
    stop(sprintf("Failed to fetch FRED series %s: %s", spec$id, e$message))
  })
  
  # Standardize column names
  colnames(df) <- c("date", spec$id)
  
  # Ensure date format and numeric value
  df$date <- as.Date(df$date)
  df[[spec$id]] <- as.numeric(df[[spec$id]])
  
  # Filter out any non-finite rows (e.g. '.' represented missing in raw FRED)
  df <- df |> filter(!is.na(date) & !is.na(.data[[spec$id]]))
  
  # Quality Assurance & Sanity Assertions
  stopifnot(
    "Dataframe must not be empty" = nrow(df) > 100,
    "Date column must be Date class" = inherits(df$date, "Date"),
    "Values must be numeric" = is.numeric(df[[spec$id]])
  )
  
  # Save raw dataset
  raw_file <- file.path(raw_dir, paste0("fred_", tolower(spec$id), ".csv"))
  write_csv(df, raw_file)
  cat(sprintf("  -> Saved %d rows to %s (Range: %s to %s)\n", 
              nrow(df), basename(raw_file), min(df$date), max(df$date)))
  
  # Log provenance metadata
  metadata_records[[spec$id]] <- tibble(
    series_id = spec$id,
    title = spec$title,
    source_agency = spec$source,
    frequency = spec$frequency,
    units = spec$units,
    seasonal_adj = spec$seasonal_adj,
    url = spec$url,
    download_timestamp = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    start_date = as.character(min(df$date)),
    end_date = as.character(max(df$date)),
    n_observations = nrow(df),
    raw_file = basename(raw_file)
  )
}

# 4. Save metadata.csv for full provenance tracking
metadata_df <- bind_rows(metadata_records)
metadata_file <- file.path(raw_dir, "metadata.csv")
write_csv(metadata_df, metadata_file)

cat("==============================================================================\n")
cat("Metadata catalog saved to:", metadata_file, "\n")
cat("FRED acquisition completed successfully!\n")
cat("==============================================================================\n")
