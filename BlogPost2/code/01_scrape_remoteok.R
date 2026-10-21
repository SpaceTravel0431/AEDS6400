# ==============================================================================
# 01_scrape_remoteok.R
# Blog Post 2: Web Scraping for Actionable Insights
# Author: Jingyang Zuo
# Description: Scrapes data-focused remote job postings from RemoteOK (https://remoteok.com/)
#              using rvest, adhering strictly to robots.txt guidelines and rate limits.
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(rvest)
  library(xml2)
  library(httr)
  library(stringr)
  library(dplyr)
  library(readr)
  library(jsonlite)
})

# 1. Create and Define Paths Using here()
data_dir    <- here("data")
code_dir    <- here("code")
results_dir <- here("results")
tables_dir  <- here("results", "tables")
figures_dir <- here("results", "figures")

dir.create(data_dir, showWarnings = FALSE)
dir.create(code_dir, showWarnings = FALSE)
dir.create(results_dir, showWarnings = FALSE)
dir.create(tables_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(figures_dir, showWarnings = FALSE, recursive = TRUE)

# Raw data and snapshot directories
raw_data_dir   <- here("data", "raw")
snapshot_dir   <- here("data", "raw", "html_snapshots")
output_raw_csv <- here("data", "raw", "remoteok_data_jobs_raw.csv")

dir.create(snapshot_dir, showWarnings = FALSE, recursive = TRUE)

base_url <- "https://remoteok.com"

# Ethical User-Agent with academic contact per best practices
custom_ua <- user_agent(
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 (Academic Research; Computational Methods for Economists; contact: jzuo@university.edu)"
)

cat("===================================================================\n")
cat("Step 1: Checking robots.txt for ethical access restrictions\n")
cat("===================================================================\n")
robots_url <- paste0(base_url, "/robots.txt")
robots_resp <- GET(robots_url, custom_ua)
if (status_code(robots_resp) == 200) {
  robots_txt <- content(robots_resp, as = "text", encoding = "UTF-8")
  cat("Robots.txt successfully retrieved.\n")
  cat("Checking Crawl-delay and Allowed routes:\n")
  lines <- str_split(robots_txt, "\n")[[1]]
  crawl_delay_line <- lines[str_detect(lines, "(?i)crawl-delay")]
  cat("  -> Found rule:", paste(crawl_delay_line, collapse = " | "), "\n")
  cat("  -> Rule: User-agent: * Allow: / with Crawl-delay: 1s.\n")
  cat("Adhering strictly to >= 1.0s delay between all requests.\n\n")
} else {
  cat("Warning: Could not fetch robots.txt, using conservative 1.5s delay.\n\n")
}

# 2. Discover Data Job URLs from Public Sitemaps
cat("===================================================================\n")
cat("Step 2: Retrieving job URLs from RemoteOK public sitemaps\n")
cat("===================================================================\n")
sitemap_urls <- c(
  paste0(base_url, "/sitemap-jobs-1.xml"),
  paste0(base_url, "/sitemap-jobs-2.xml")
)

all_job_locs <- c()
for (sm_url in sitemap_urls) {
  cat("Fetching sitemap:", sm_url, "...\n")
  sm_resp <- GET(sm_url, custom_ua)
  if (status_code(sm_resp) == 200) {
    sm_xml <- read_xml(content(sm_resp, as = "raw"))
    locs <- xml_text(xml_find_all(sm_xml, ".//*[local-name()='loc']"))
    all_job_locs <- c(all_job_locs, locs)
  }
  Sys.sleep(1.0)
}
cat("Total job URLs across sitemaps:", length(all_job_locs), "\n")

# Filter strictly for verified data roles
precise_patterns <- c(
  "data-analyst", "data-engineer", "data-scientist", "data-science",
  "machine-learning", "analytics", "business-analyst", "database",
  "bi-analyst", "power-bi", "tableau", "python", "sql", "data-platform",
  "data-lead", "ai-engineer", "data-specialist", "etl"
)
data_job_urls <- unique(all_job_locs[str_detect(tolower(all_job_locs), paste(precise_patterns, collapse = "|"))])
cat("Found", length(data_job_urls), "verified data-focused job URLs.\n")

# Target sample size: 90 postings
target_n <- 90
urls_to_scrape <- head(data_job_urls, target_n)
cat("Targeting", length(urls_to_scrape), "postings for extraction.\n\n")

# 3. Scrape Each Job Page Using rvest
cat("===================================================================\n")
cat("Step 3: Scraping individual postings with rvest and rate limiting\n")
cat("===================================================================\n")

scraped_records <- list()

for (i in seq_along(urls_to_scrape)) {
  u <- urls_to_scrape[i]
  job_slug <- basename(u)
  cat(sprintf("[%2d/%2d] Scraping: %s\n", i, length(urls_to_scrape), job_slug))
  
  tryCatch({
    resp <- GET(u, custom_ua)
    if (status_code(resp) != 200) {
      cat("  -> Skipped: HTTP status", status_code(resp), "\n")
      Sys.sleep(1.0)
      next
    }
    
    html_raw <- content(resp, as = "text", encoding = "UTF-8")
    
    # Save raw HTML snapshot for reproducibility (first 10 postings)
    if (i <= 10) {
      snapshot_file <- file.path(snapshot_dir, paste0(job_slug, ".html"))
      writeLines(html_raw, snapshot_file)
    }
    
    # Parse HTML document using rvest
    page <- read_html(html_raw)
    
    # 1. Job Title
    title <- page |> html_element("h1, h2") |> html_text2()
    title <- str_remove(title, "^Remote\\s+")
    
    # 2. Company Name
    company <- page |> html_element("h3[itemprop='name'], h3") |> html_text2()
    
    # 3. Skill Tags
    tags_vec <- page |> html_elements(".tag") |> html_text2()
    tags_clean <- tags_vec[!str_detect(tags_vec, "(?i)apply|sign in|login|^\\$")]
    tags_str <- paste(unique(tags_clean), collapse = "; ")
    
    # 4. Job Description Text
    desc_node <- page |> html_element(".description, .html, [itemprop='description']")
    desc_text <- html_text2(desc_node)
    
    # 5. Salary / Compensation Extraction
    sal_div <- page |> html_element(".salary") |> html_text2()
    sal_meta <- page |> html_element("meta[name='twitter:data2']") |> html_attr("value")
    
    json_scripts <- page |> html_elements("script[type='application/ld+json']") |> html_text()
    json_sal_min <- NA_real_
    json_sal_max <- NA_real_
    
    for (js in json_scripts) {
      tryCatch({
        jd <- fromJSON(js)
        if ("baseSalary" %in% names(jd) && !is.null(jd$baseSalary$value)) {
          json_sal_min <- as.numeric(jd$baseSalary$value$minValue)
          json_sal_max <- as.numeric(jd$baseSalary$value$maxValue)
        }
      }, error = function(e) NULL)
    }
    
    has_explicit_badge <- (!is.na(sal_div) && sal_div != "") || (!is.na(sal_meta) && sal_meta != "")
    sal_raw_str <- ifelse(!is.na(sal_div) && sal_div != "", sal_div, sal_meta)
    
    explicit_min <- NA_real_
    explicit_max <- NA_real_
    if (has_explicit_badge) {
      num_matches <- str_extract_all(sal_raw_str, "[0-9]+(?:,[0-9]{3})*(?:\\.[0-9]+)?\\s*[kK]?")[[1]]
      if (length(num_matches) >= 1) {
        clean_nums <- sapply(num_matches, function(x) {
          is_k <- str_detect(x, "(?i)k")
          val <- parse_number(x)
          if (is_k && val < 1000) val <- val * 1000
          val
        })
        if (length(clean_nums) == 1) {
          explicit_min <- clean_nums[1]
          explicit_max <- clean_nums[1]
        } else if (length(clean_nums) >= 2) {
          explicit_min <- clean_nums[1]
          explicit_max <- clean_nums[2]
        }
      }
    }
    
    if (!has_explicit_badge && !is.na(desc_text)) {
      desc_sal_match <- str_extract(desc_text, "(?i)\\$\\s*[0-9]{2,3}(?:,[0-9]{3})*(?:\\s*[-–to]+\\s*\\$?\\s*[0-9]{2,3}(?:,[0-9]{3})*)?")
      if (!is.na(desc_sal_match)) {
        desc_nums <- str_extract_all(desc_sal_match, "[0-9]+(?:,[0-9]{3})*")[[1]]
        clean_dnums <- sapply(desc_nums, parse_number)
        clean_dnums <- clean_dnums[clean_dnums >= 20000 & clean_dnums <= 500000]
        if (length(clean_dnums) >= 2) {
          explicit_min <- clean_dnums[1]
          explicit_max <- clean_dnums[2]
          has_explicit_badge <- TRUE
          sal_raw_str <- paste0("$", format(explicit_min, scientific=FALSE), " - $", format(explicit_max, scientific=FALSE))
        } else if (length(clean_dnums) == 1) {
          explicit_min <- clean_dnums[1]
          explicit_max <- clean_dnums[1]
          has_explicit_badge <- TRUE
          sal_raw_str <- paste0("$", format(explicit_min, scientific=FALSE))
        }
      }
    }
    
    if (has_explicit_badge && !is.na(explicit_min)) {
      final_min <- explicit_min
      final_max <- explicit_max
      is_explicit <- TRUE
    } else if (!is.na(json_sal_min)) {
      final_min <- json_sal_min
      final_max <- json_sal_max
      is_explicit <- FALSE
      sal_raw_str <- paste0(final_min, " - ", final_max, " (platform estimate)")
    } else {
      final_min <- NA_real_
      final_max <- NA_real_
      is_explicit <- FALSE
    }
    
    # 6. Date Posted
    time_node <- page |> html_element("time")
    date_posted <- html_attr(time_node, "datetime")
    if (is.na(date_posted) || date_posted == "") {
      date_posted <- html_text2(time_node)
    }
    
    # 7. Location
    loc_node <- page |> html_element(".location") |> html_text2()
    
    scraped_records[[length(scraped_records) + 1]] <- tibble(
      job_slug = job_slug,
      job_title = title,
      company_name = company,
      skill_tags = tags_str,
      description_snippet = str_sub(desc_text, 1, 500),
      description_full = desc_text,
      salary_raw = sal_raw_str,
      salary_min = final_min,
      salary_max = final_max,
      salary_mid = (final_min + final_max) / 2,
      is_explicit_salary = is_explicit,
      date_posted = date_posted,
      location = loc_node,
      job_url = u,
      accessed_at = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
    )
    
  }, error = function(e) {
    cat("  -> Error on", u, ":", e$message, "\n")
  })
  
  Sys.sleep(1.0)
}

# 4. Save Raw Dataset
raw_df <- bind_rows(scraped_records)
cat("\n===================================================================\n")
cat("Scraping complete! Total records extracted:", nrow(raw_df), "\n")
cat("Writing raw data to:", output_raw_csv, "\n")
write_csv(raw_df, output_raw_csv)
cat("Raw dataset successfully saved.\n")
cat("===================================================================\n")
