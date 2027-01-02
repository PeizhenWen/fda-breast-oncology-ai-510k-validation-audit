#!/usr/bin/env Rscript
# Breast Oncology AI/ML Regulatory Audit — R 4.5.3 Survival Analysis Engine
# Computes Time-Zero (earliest FDA authorization date) Kaplan-Meier cumulative
# incidence of post-authorization prospective ClinicalTrials.gov trial initiation:
#   - Primary unit: N = 30 distinct commercial brand lines (decomposed from prior buckets)
#   - Applicant-level sensitivity: N = 29 unique FDA applicant entities
#   - Within each unit: Primary (verified pre-cutoff trials, excl. post-cutoff NCT07882420
#     & unrelated questionnaire NCT04996316) + Conservative confirmed ACTUAL-start sensitivity
#     (additionally excluding UNKNOWN-status, ESTIMATED-start NCT06232070)

suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
base_dir <- if (length(args) >= 1) args[1] else getwd()
res_dir <- file.path(base_dir, "_WORK", "03_results")
ver_dir <- file.path(base_dir, "_WORK", "06_verification")
dir.create(ver_dir, recursive = TRUE, showWarnings = FALSE)
capture.output(sessionInfo(), file = file.path(ver_dir, "r_session_info.txt"))

fit_one_km <- function(df, time_col, event_col) {
  f <- survfit(Surv(df[[time_col]], df[[event_col]]) ~ 1)
  max_t <- max(df[[time_col]], na.rm = TRUE)
  km_at <- function(t_yr) {
    if (t_yr > max_t) {
      return(list(time_yr = t_yr, n_risk = 0L, inc = NA, inc_pct = NA, lcl = NA, ucl = NA, lcl_pct = NA, ucl_pct = NA))
    }
    s <- summary(f, times = t_yr)
    list(
      time_yr = t_yr,
      n_risk = as.integer(s$n.risk),
      inc = round(1 - unname(s$surv), 4),
      inc_pct = round((1 - unname(s$surv)) * 100, 1),
      lcl = round(max(0, 1 - unname(s$upper)), 4),
      ucl = round(min(1, 1 - unname(s$lower)), 4),
      lcl_pct = round(max(0, 1 - unname(s$upper)) * 100, 1),
      ucl_pct = round(min(1, 1 - unname(s$lower)) * 100, 1)
    )
  }
  sf_sum <- summary(f)
  curve_df <- data.frame(
    time = c(0, sf_sum$time),
    surv = c(1, sf_sum$surv),
    inc = c(0, 1 - sf_sum$surv),
    lcl = c(0, pmax(0, 1 - sf_sum$upper)),
    ucl = c(0, pmin(1, 1 - sf_sum$lower)),
    n_risk = c(nrow(df), sf_sum$n.risk)
  )
  list(
    n_brands = nrow(df),
    n_events = as.integer(sum(df[[event_col]])),
    pct_ever = round(mean(df[[event_col]]) * 100, 1),
    inc_1yr = km_at(1),
    inc_3yr = km_at(3),
    inc_5yr = km_at(5),
    inc_10yr = km_at(10),
    curve = curve_df
  )
}

km_path <- file.path(res_dir, "brand_postauth_trial_km.csv")
stopifnot(file.exists(km_path))
kdf <- read.csv(km_path, stringsAsFactors = FALSE)

prim <- fit_one_km(kdf, "time_years", "has_postauth_prosp_trial")
cons <- fit_one_km(kdf, "time_years_confirmed", "has_confirmed_postauth_trial")

app_path <- file.path(res_dir, "applicant_postauth_trial_km.csv")
app_out <- NULL
if (file.exists(app_path)) {
  adf <- read.csv(app_path, stringsAsFactors = FALSE)
  app_prim <- fit_one_km(adf, "time_years", "has_postauth_prosp_trial")
  app_cons <- fit_one_km(adf, "time_years_confirmed", "has_confirmed_postauth_trial")
  app_out <- list(primary = app_prim, conservative_confirmed_sensitivity = app_cons)
}

out <- c(
  list(r_version = paste(R.version$major, R.version$minor, sep = ".")),
  prim,
  list(
    conservative_confirmed_sensitivity = cons,
    applicant_29_sensitivity = app_out
  )
)

write_json(out, file.path(res_dir, "r_km_stats.json"), auto_unbox = TRUE, pretty = TRUE)
cat(sprintf(
  "[R %s KM OK] Brands(%d): Prim %d/%d (3y=%.1f%%, 5y=%.1f%%, 10y=%.1f%% [n_risk=%d]) | Conf %d/%d (3y=%.1f%%, 5y=%.1f%%, 10y=%.1f%%)\n",
  out$r_version, prim$n_brands, prim$n_events, prim$n_brands,
  prim$inc_3yr$inc_pct, prim$inc_5yr$inc_pct, prim$inc_10yr$inc_pct, prim$inc_10yr$n_risk,
  cons$n_events, cons$n_brands, cons$inc_3yr$inc_pct, cons$inc_5yr$inc_pct, cons$inc_10yr$inc_pct
))
if (!is.null(app_out)) {
  cat(sprintf(
    "[R %s KM OK] Applicants(%d): Prim %d/%d (3y=%.1f%%, 5y=%.1f%%, 10y=%.1f%% [n_risk=%d]) | Conf %d/%d (10y=%.1f%%)\n",
    out$r_version, app_out$primary$n_brands, app_out$primary$n_events, app_out$primary$n_brands,
    app_out$primary$inc_3yr$inc_pct, app_out$primary$inc_5yr$inc_pct, app_out$primary$inc_10yr$inc_pct, app_out$primary$inc_10yr$n_risk,
    app_out$conservative_confirmed_sensitivity$n_events, app_out$conservative_confirmed_sensitivity$n_brands,
    app_out$conservative_confirmed_sensitivity$inc_10yr$inc_pct
  ))
}
