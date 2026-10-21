# ==============================================================================
# 01_acquire_ipums_cps.R
# Blog Post 3: Data Visualization with the U.S. Labor Market (IPUMS CPS)
# Author: Jingyang Zuo
# Course: AEDS 6400: Computational Methods for Economists
# Description: Programmatically defines, submits, and downloads official IPUMS
#              CPS microdata extracts via the IPUMS API (ipumsr) if missing.
#              Identifies matching extract pairs (XML and CSV.GZ), parses DDI
#              Codebook XML, preserves provenance metadata without overwriting
#              original access timestamps, and conducts preliminary sample sanity checks.
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(readr)
  library(dplyr)
  library(xml2)
  library(ipumsr)
})

here::i_am("code/01_acquire_ipums_cps.R")

# 1. Path Configuration
raw_dir      <- here("data", "raw")
results_dir  <- here("results")
tables_dir   <- here("results", "tables")
figures_dir  <- here("results", "figures")

dir.create(raw_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(results_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

metadata_file <- here("data", "raw", "metadata.csv")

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

# 2. Check for Matching Extract Files or Download via IPUMS API
matched <- find_matching_extract_files(raw_dir)

if (is.null(matched)) {
  # API key is only validated when local matching files are missing
  api_key <- Sys.getenv("IPUMS_API_KEY")
  if (!nzchar(api_key)) {
    stop(
      "IPUMS_API_KEY is required to download CPS data. ",
      "Register with IPUMS and configure your API key in ~/.Renviron or the project directory."
    )
  }

  cat("Local matching IPUMS extract files not found. Submitting extract via IPUMS API...\n")
  
  samples_to_request <- c(
    "cps1994_03b", "cps2000_03b", "cps2004_03b", "cps2008_03b", 
    "cps2010_03b", "cps2014_03b", "cps2018_03b", "cps2021_03b", "cps2024_03b"
  )
  
  ext_def <- define_extract_micro(
    collection = "cps",
    description = "IPUMS CPS LFP Across Age Groups 1994-2024",
    samples = samples_to_request,
    variables = c("YEAR", "MONTH", "WTFINL", "AGE", "SEX", "EDUC", "EMPSTAT", "LABFORCE"),
    data_format = "csv"
  )
  
  submitted <- submit_extract(ext_def)
  cat("Successfully submitted IPUMS extract number:", submitted$number, "\n")
  cat("Waiting for IPUMS servers to compile the microdata extract...\n")
  
  ready_extract <- wait_for_extract(submitted)
  cat("Extract is ready! Downloading to:", raw_dir, "\n")
  download_extract(ready_extract, download_dir = raw_dir, overwrite = TRUE)
  
  matched <- find_matching_extract_files(raw_dir)
}

if (is.null(matched)) {
  stop("Failed to locate or download matching IPUMS extract files (.xml and .csv.gz) in: ", raw_dir)
}

ddi_file  <- matched$ddi_file
data_file <- matched$data_file

cat("Identified matching IPUMS extract pair (Extract #", matched$number, ") in data/raw/:\n", sep = "")
cat("  - DDI Codebook:", ddi_file, "\n")
cat("  - Microdata GZ:", data_file, "\n")

# 3. Attach Provenance Metadata (Preserving Original Download Timestamp)
orig_accessed <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
if (file.exists(metadata_file)) {
  existing_meta <- tryCatch(read_csv(metadata_file, show_col_types = FALSE), error = function(e) NULL)
  if (!is.null(existing_meta) && "accessed_at" %in% names(existing_meta) && nrow(existing_meta) > 0) {
    orig_accessed <- existing_meta$accessed_at[1]
  }
}

metadata <- tibble(
  source = "IPUMS CPS (Minnesota Population Center)",
  source_url = "https://cps.ipums.org/cps/",
  accessed_at = orig_accessed,
  last_verified_at = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"),
  collection = "cps",
  extract_description = "IPUMS CPS LFP Across Age Groups 1994-2024 (March Basic Monthly)",
  samples = "cps1994_03b, cps2000_03b, cps2004_03b, cps2008_03b, cps2010_03b, cps2014_03b, cps2018_03b, cps2021_03b, cps2024_03b",
  variables = "YEAR, MONTH, SERIAL, PERNUM, WTFINL, AGE, SEX, EDUC, EMPSTAT, LABFORCE",
  sample_universe = "Civilian noninstitutional population aged 16+ (in analysis; raw CPS extract covers all ages)"
)

write_csv(metadata, metadata_file)
cat("Provenance metadata written to:", metadata_file, "(Preserved original acquisition timestamp:", orig_accessed, ")\n\n")

# 4. Parse and Audit DDI XML Codebook
cat("=== Parsing and Verifying IPUMS DDI XML Codebook ===\n")
ddi_obj <- read_ipums_ddi(ddi_file)
cat("Study Title:", ddi_obj$file_name, "\n")
cat("Conditions:", substr(ddi_obj$conditions, 1, 120), "...\n")
cat("Variables documented in DDI:", length(ddi_obj$var_info$var_name), "\n")
for (i in seq_along(ddi_obj$var_info$var_name)) {
  cat(sprintf("  - %-10s : %s\n", ddi_obj$var_info$var_name[i], ddi_obj$var_info$var_label[i]))
}

# 5. Sanity Checks on Microdata Sample (Preliminary Audit)
cat("\n=== Running Sanity Checks on Microdata Sample (First 5,000 Rows Audit) ===\n")
cat("Note: This performs a preliminary sample audit. Comprehensive microdata cleaning and validation across all 1.12M rows is conducted in 02_clean_and_visualize.R.\n")
micro_sample <- read_ipums_micro(ddi_obj, data_file = data_file, n_max = 5000, verbose = FALSE)
cat("Audit sample loaded:", nrow(micro_sample), "rows\n")

required_vars <- c("YEAR", "MONTH", "WTFINL", "AGE", "SEX", "EDUC", "EMPSTAT", "LABFORCE")
missing_vars <- setdiff(required_vars, names(micro_sample))
if (length(missing_vars) > 0) {
  stop("Missing required IPUMS variables: ", paste(missing_vars, collapse = ", "))
}

stopifnot(nrow(micro_sample) > 0)
civ_adults <- micro_sample |> filter(AGE >= 16, LABFORCE %in% c(1, 2))
stopifnot(nrow(civ_adults) > 0)
stopifnot(all(civ_adults$WTFINL > 0))
stopifnot(all(civ_adults$LABFORCE %in% c(1, 2)))

cat("Microdata preliminary sample checks passed successfully! Variables and weights are valid.\n")
cat("Acquisition pipeline complete.\n")
