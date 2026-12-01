# Load the Python exports (data/export/*.rds) into R.
# NOTE: written without an R install to test against -- run it once and fix anything that breaks.
#
# Run from the project root:  Rscript r/00_load_exports.R
# Python side produces these via notebooks/01_data_audit.ipynb and 03_baselines_and_models.ipynb.

library(dplyr)
library(tidyr)

exp_dir <- file.path("data", "export")

# Tidy cleaned data: one row per (date, station); columns = tmax, tmean, tmin, dpmean, pmean, u, v, ...
w <- readRDS(file.path(exp_dir, "weather_clean_long.rds"))
w$date <- as.Date(w$date)

stations <- readRDS(file.path(exp_dir, "stations.rds"))        # station, lat, lon, is_target
cleaning_log <- readRDS(file.path(exp_dir, "cleaning_log.rds")) # every value removed + reason

target_stations <- c("ABQ", "ATL", "BOS", "DEN", "DFW", "DLH", "DTW", "EYW",
                     "IAD", "LAN", "LAX", "SEA", "SFO", "SLC", "TVC")

# --- climatology: same model as wx/climatology.py (3 harmonics, period 365.2425 days) ---------
harmonics <- function(date, K = 3) {
  t <- as.numeric(date - as.Date("2000-01-01"))
  X <- sapply(1:K, function(k) cbind(cos(2 * pi * k * t / 365.2425), sin(2 * pi * k * t / 365.2425)))
  X <- matrix(X, nrow = length(t))
  colnames(X) <- as.vector(t(outer(1:K, c("cos", "sin"), function(k, f) paste0(f, k))))
  X
}

fit_clim <- function(df, var, K = 3) {
  # df: rows for one station; returns an lm of var ~ harmonics(date)
  lm(df[[var]] ~ harmonics(df$date, K))
}

# --- backtest outputs from Python ---------------------------------------------------------------
metrics <- readRDS(file.path(exp_dir, "backtest_metrics_all_origins.rds"))  # model, station, var, horizon, mse, ...
preds <- readRDS(file.path(exp_dir, "backtest_preds_protocol.rds"))         # protocol-origin predictions
preds$origin <- as.Date(preds$origin)
preds$target_date <- as.Date(preds$target_date)

# headline: protocol MSE by model
preds %>% group_by(model) %>% summarise(mse = mean(err^2), n = n())
