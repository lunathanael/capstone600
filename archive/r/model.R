# Final forecasting model for the STAT 600 capstone (R port of the Python package wx/).
# Packages: dplyr, tidyr, purrr   ->   install.packages(c("dplyr", "tidyr", "purrr"))
#
#   prediction(airport, var, t+h) = climatology(airport, var, t+h)
#                                 + 0.5 * per-airport ridge(national anomaly field, days t and t-1)
#                                 + 0.5 * partially pooled ridge(station-relative anomaly features)
#
# Data model: `wx` is a named list with one numeric matrix per weather variable (wx$tmax, wx$pmean, ...).
# Rows are a complete daily calendar (rownames "YYYY-MM-DD"), columns are the airport codes.
# Usage: source("r/model.R") from the project root, or run r/run.R.

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
})
if (!exists("R_DIR")) R_DIR <- "r"

# ---- settings -------------------------------------------------------------------------------------

TARGET_STATIONS <- c("ABQ", "ATL", "BOS", "DEN", "DFW", "DLH", "DTW", "EYW",
                     "IAD", "LAN", "LAX", "SEA", "SFO", "SLC", "TVC")
TARGETS <- c("tmax", "tmean", "tmin")
HORIZONS <- 1:5
HISTORY_DAYS <- 15                 # features may only use days t-14 .. t
ORIGIN_DAY <- 15                   # validation: see days 1-15, forecast from the 15th

FIELD_VARS <- c("tmax", "tmin", "dpmean", "pmean", "u", "v", "cloud", "hmean", "precip")
ROLL_VARS <- c("tmean", "pmean", "dpmean")   # also used as 15-day trailing means

FINAL <- list(
  clim_harmonics = 3,
  ridge_alpha = c(3000, 3000, 10000, 10000, 30000),      # per-airport ridge, by horizon
  pool_alpha = 1000,                                      # pooled (shared) ridge
  pool_alpha_dev = c(300, 1000, 3000, 10000, 30000),      # each airport's deviation from it, by horizon
  weight_ridge = 0.5
)

RAW_TO_SHORT <- c(
  "Max.TemperatureF" = "tmax", "Mean.TemperatureF" = "tmean", "Min.TemperatureF" = "tmin",
  "Max.Dew.PointF" = "dpmax", "MeanDew.PointF" = "dpmean", "Min.DewpointF" = "dpmin",
  "Max.Humidity" = "hmax", "Mean.Humidity" = "hmean", "Min.Humidity" = "hmin",
  "Max.Sea.Level.PressureIn" = "pmax", "Mean.Sea.Level.PressureIn" = "pmean",
  "Min.Sea.Level.PressureIn" = "pmin", "Max.VisibilityMiles" = "vismax",
  "Mean.VisibilityMiles" = "vismean", "Min.VisibilityMiles" = "vismin",
  "Max.Wind.SpeedMPH" = "wmax", "Mean.Wind.SpeedMPH" = "wmean", "Max.Gust.SpeedMPH" = "gust",
  "PrecipitationIn" = "precip", "CloudCover" = "cloud", "WindDirDegrees" = "wdir"
)
TRACE_PRECIP <- 0.005              # "T" = trace precipitation

# physically plausible ranges; anything outside -> NA
BOUNDS <- list(
  tmax = c(-50, 125), tmean = c(-50, 125), tmin = c(-50, 125),
  dpmax = c(-60, 90), dpmean = c(-60, 90), dpmin = c(-60, 90),
  hmax = c(0, 100), hmean = c(0, 100), hmin = c(0, 100),
  pmax = c(27.5, 31.5), pmean = c(27.5, 31.5), pmin = c(27.5, 31.5),
  vismax = c(0, 20), vismean = c(0, 20), vismin = c(0, 20),
  wmax = c(0, 80), wmean = c(0, 60), gust = c(0, 120),
  precip = c(0, 15), cloud = c(0, 8), wdir = c(0, 360)
)

# ---- reading and cleaning -------------------------------------------------------------------------

# Dates of a raw data.frame: a 'date' column if present, else the row names (e.g. "2005-1-1").
raw_dates <- function(df) {
  if ("date" %in% names(df)) return(as.Date(df$date))
  d <- as.Date(rownames(df), tryFormats = c("%Y-%m-%d", "%Y/%m/%d"))
  if (anyNA(d)) stop("could not parse row names as dates; add a 'date' column")
  d
}

# Raw data.frame (columns like "DTW_Max.TemperatureF") -> wx list on a complete daily calendar.
parse_raw <- function(df) {
  dates <- raw_dates(df)
  calendar <- seq(min(dates), max(dates), by = "day")
  cols <- tibble(name = setdiff(names(df), "date")) |>
    extract(name, c("station", "raw"), "^([^_]+)_(.*)$", remove = FALSE) |>
    mutate(var = unname(RAW_TO_SHORT[raw])) |>
    filter(!is.na(var))
  stations <- sort(unique(cols$station))
  as_number <- function(x) {
    x <- trimws(as.character(x))
    x[x == "T"] <- TRACE_PRECIP
    suppressWarnings(as.numeric(x))
  }
  split(cols, cols$var) |> map(function(g) {
    m <- matrix(NA_real_, length(calendar), length(stations), dimnames = list(format(calendar), stations))
    m[match(dates, calendar), g$station] <- sapply(g$name, function(n) as_number(df[[n]]))
    m
  })
}

wx_dates <- function(wx) as.Date(rownames(wx[[1]]))

# Row t of the result holds row t-k of m (k < 0 looks ahead); rows that fall off the ends are NA.
lag_rows <- function(m, k) {
  idx <- seq_len(nrow(m)) - k
  idx[idx < 1 | idx > nrow(m)] <- NA
  out <- m[idx, , drop = FALSE]
  dimnames(out) <- dimnames(m)
  out
}

# Centred 5-day rolling median, needing at least 2 values.
rolling_median5 <- function(x) {
  n <- length(x)
  map_dbl(seq_len(n), function(t) {
    w <- na.omit(x[max(1, t - 2):min(n, t + 2)])
    if (length(w) >= 2) median(w) else NA_real_
  })
}

clean_wx <- function(wx, spike_tol = 15, isolated_tol = 30) {
  # 0. wind direction -1 means calm: direction unknown, wind vector = 0
  calm <- !is.na(wx$wdir) & wx$wdir == -1
  wx$wdir[calm] <- NA
  # 1. physical bounds
  for (v in intersect(names(BOUNDS), names(wx))) {
    b <- BOUNDS[[v]]
    wx[[v]][!is.na(wx[[v]]) & (wx[[v]] < b[1] | wx[[v]] > b[2])] <- NA
  }
  # 2. impossible triplets (tmin > tmax, tmean outside them, or tmean far from (tmax+tmin)/2):
  #    drop whichever member is a spike vs its 5-day rolling median
  tx <- wx$tmax; tm <- wx$tmean; tn <- wx$tmin
  bad <- (tn > tx) | (tm > tx + 1) | (tm < tn - 1) | (abs(tm - (tx + tn) / 2) > 8)
  bad[is.na(bad)] <- FALSE
  for (s in colnames(bad)[colSums(bad) > 0]) for (v in TARGETS) {
    x <- wx[[v]][, s]
    spike <- bad[, s] & abs(x - rolling_median5(x)) > spike_tol
    wx[[v]][which(spike), s] <- NA
  }
  # 3. isolated one-day spikes: > isolated_tol away from BOTH neighbours, in the same direction
  for (v in TARGETS) {
    a <- wx[[v]] - lag_rows(wx[[v]], 1)
    b <- wx[[v]] - lag_rows(wx[[v]], -1)
    wx[[v]][which(sign(a) == sign(b) & abs(a) > isolated_tol & abs(b) > isolated_tol)] <- NA
  }
  # wind vector (meteorological convention: u > 0 blows toward the east)
  rad <- wx$wdir * pi / 180
  wx$u <- -wx$wmean * sin(rad); wx$u[calm] <- 0
  wx$v <- -wx$wmean * cos(rad); wx$v[calm] <- 0
  wx
}

load_weather_rda <- function(path) {
  e <- new.env()
  clean_wx(parse_raw(get(load(path, envir = e)[1], envir = e)))
}

read_coords <- function(path = file.path(R_DIR, "stations.csv")) read.csv(path, stringsAsFactors = FALSE)

# ---- climatology: 3-harmonic regression per (variable, station) -----------------------------------

harmonics <- function(dates, K) {
  w <- 2 * pi * as.numeric(as.Date(dates) - as.Date("2000-01-01")) / 365.2425
  cbind(1, do.call(cbind, map(seq_len(K), ~ cbind(cos(.x * w), sin(.x * w)))))
}

fit_climatology <- function(wx, K = 3) {
  used <- Reduce(`|`, map(wx, ~ rowSums(!is.na(.x)) > 0))   # skip blanked rows (held-out year)
  D <- harmonics(wx_dates(wx)[used], K)
  map(wx, function(m) apply(m[used, , drop = FALSE], 2, function(y) {
    ok <- !is.na(y)
    if (sum(ok) > 5 * ncol(D)) qr.coef(qr(D[ok, , drop = FALSE]), y[ok]) else rep(NA_real_, ncol(D))
  }))
}

clim_predict <- function(clim, dates, var) harmonics(dates, (nrow(clim[[var]]) - 1) / 2) %*% clim[[var]]

anomalies <- function(wx, clim) {
  vars <- intersect(names(wx), names(clim))
  map(set_names(vars), ~ wx[[.x]] - clim_predict(clim, wx_dates(wx), .x)[, colnames(wx[[.x]]), drop = FALSE])
}

# ---- features and targets (all in anomaly space; missing feature -> 0 = "assume climatology") ------

# Trailing mean over the last w rows (including the current one), ignoring NA.
trailing_mean <- function(m, w) {
  window_sum <- function(x) {
    cs <- apply(x, 2, cumsum); dim(cs) <- dim(x)
    back <- lag_rows(cs, w); back[is.na(back)] <- 0
    cs - back
  }
  n <- window_sum(1 * !is.na(m))
  out <- window_sum(replace(m, is.na(m), 0)) / n
  out[n == 0] <- NA
  dimnames(out) <- dimnames(m)
  out
}

seasonal_terms <- function(dates) {
  doy <- as.numeric(format(as.Date(dates), "%j")) / 365.25
  cbind(cos1 = cos(2 * pi * doy), sin1 = sin(2 * pi * doy), cos2 = cos(4 * pi * doy), sin2 = sin(4 * pi * doy))
}

# Rows of m `lag` days before each origin row (lag < 0 looks ahead); NA past the ends.
rows_at <- function(m, rows, lag) {
  idx <- rows - lag
  idx[idx < 1 | idx > nrow(m)] <- NA
  m[idx, , drop = FALSE]
}

# Variable v at `stations`, `lag` days before each origin, with columns named "STATION_v".
at_lag <- function(anom, v, rows, stations, lag) {
  m <- rows_at(anom[[v]][, stations, drop = FALSE], rows, lag)
  colnames(m) <- paste(stations, v, sep = "_")
  m
}

# Per-airport ridge design: the whole national field (9 vars x every station, today and yesterday),
# tmean at the target airports, 15-day trailing means, and seasonal terms.
field_features <- function(anom, rows) {
  all_st <- colnames(anom[[1]])
  lagged <- function(vars, stations, lag)
    map(vars, ~ at_lag(anom, .x, rows, stations, lag)) |> map(~ `colnames<-`(.x, paste0(colnames(.x), "_l", lag)))
  rolled <- map(ROLL_VARS, function(v) {
    m <- trailing_mean(anom[[v]], HISTORY_DAYS)[rows, , drop = FALSE]
    `colnames<-`(m, paste0(all_st, "_", v, "_r", HISTORY_DAYS))
  })
  X <- do.call(cbind, c(lagged(FIELD_VARS, all_st, 0), lagged(FIELD_VARS, all_st, 1),
                        lagged("tmean", TARGET_STATIONS, 0), lagged("tmean", TARGET_STATIONS, 1),
                        rolled, list(seasonal_terms(rownames(anom[[1]])[rows]))))
  X[is.na(X)] <- 0
  X
}

# Targets: anomalies of tmax/tmean/tmin at origin + h (columns "STATION_var").
targets_at <- function(anom, rows, h, stations = TARGET_STATIONS)
  do.call(cbind, map(TARGETS, ~ at_lag(anom, .x, rows, stations, -h)))

# Training origins: a full 15-day history and 5 days of targets inside the data, and (optionally) no
# window [t-14, t+5] touching the held-out year.
train_rows <- function(dates, exclude_year = NULL) {
  ok <- dates >= min(dates) + HISTORY_DAYS - 1 & dates <= max(dates) - max(HORIZONS)
  if (!is.null(exclude_year)) {
    lo <- as.Date(sprintf("%d-01-01", exclude_year)) - max(HORIZONS)
    hi <- as.Date(sprintf("%d-12-31", exclude_year)) + HISTORY_DAYS - 1
    ok <- ok & !(dates >= lo & dates <= hi)
  }
  which(ok)
}

complete_rows <- function(Y) rowSums(is.na(Y)) == 0

# ---- ridge (course notes, 05_prediction): B = (X'X + alpha I)^-1 X'y on standardized X -----------

standardizer <- function(X) {
  mu <- colMeans(X)
  s <- sqrt(colMeans(sweep(X, 2, mu)^2))
  list(mu = mu, sd = ifelse(s == 0, 1, s))
}

standardize <- function(X, st) sweep(sweep(X, 2, st$mu), 2, st$sd, "/")

ridge_fit <- function(X, Y, alpha) {
  xm <- colMeans(X); ym <- colMeans(Y)
  Xc <- sweep(X, 2, xm)
  B <- solve(crossprod(Xc) + diag(alpha, ncol(X)), crossprod(Xc, sweep(Y, 2, ym)))
  list(b0 = ym - drop(xm %*% B), B = B)        # unpenalized intercept
}

ridge_predict <- function(fit, X) sweep(X %*% fit$B, 2, fit$b0, "+")

# ---- partial pooling on station-relative features --------------------------------------------------
# Each airport sees the field relative to itself: its own anomalies, and mean anomalies over stations
# in each quadrant (N/E/S/W by bearing) x distance ring (0-500, 500-1200, 1200-2500 km). Features then
# mean the same thing at every airport, so coefficients can be shared:
#   beta_s = beta_shared + ridge(y_s - X_s beta_shared; alpha_dev)
# i.e. one ridge on all 15 airports stacked, then each airport's deviation from it is ridged too.

REGIONS <- as.vector(outer(c("N", "E", "S", "W"), 1:3, paste0))

regions_for <- function(target, coords) {
  t <- filter(coords, station == target)
  rad <- pi / 180
  coords |>
    filter(station != target) |>
    mutate(
      dist = 2 * 6371 * asin(sqrt(sin((lat - t$lat) * rad / 2)^2 +
                                  cos(t$lat * rad) * cos(lat * rad) * sin((lon - t$lon) * rad / 2)^2)),
      bearing = (atan2(sin((lon - t$lon) * rad) * cos(lat * rad),
                       cos(t$lat * rad) * sin(lat * rad) - sin(t$lat * rad) * cos(lat * rad) * cos((lon - t$lon) * rad))
                 / rad + 360) %% 360,
      ring = cut(dist, c(0, 500, 1200, 2500), labels = FALSE, right = FALSE),
      quadrant = case_when(bearing >= 315 | bearing < 45 ~ "N", bearing < 135 ~ "E", bearing < 225 ~ "S", TRUE ~ "W")
    ) |>
    filter(!is.na(ring)) |>
    mutate(region = factor(paste0(quadrant, ring), levels = REGIONS)) |>
    with(split(station, region))
}

relative_features <- function(anom, rows, target, regions) {
  regions <- map(regions, ~ intersect(.x, colnames(anom[[1]])))
  region_mean <- function(m) map(regions, function(members) {
    if (length(members) == 0) return(rep(0, nrow(m)))
    r <- rowMeans(m[, members, drop = FALSE], na.rm = TRUE)
    replace(r, is.nan(r), NA)
  })
  cols <- list()
  for (lag in 0:1) {
    for (v in c(FIELD_VARS, "tmean")) cols[[sprintf("own_%s_l%d", v, lag)]] <- at_lag(anom, v, rows, target, lag)[, 1]
    for (v in FIELD_VARS) {
      means <- region_mean(rows_at(anom[[v]], rows, lag))
      cols[sprintf("%s_%s_l%d", names(means), v, lag)] <- means
    }
  }
  for (v in ROLL_VARS) {
    roll <- trailing_mean(anom[[v]], HISTORY_DAYS)[rows, , drop = FALSE]
    cols[[sprintf("own_%s_r15", v)]] <- roll[, target]
    means <- region_mean(roll)
    cols[sprintf("%s_%s_r15", names(means), v)] <- means
  }
  X <- cbind(do.call(cbind, cols), seasonal_terms(rownames(anom[[1]])[rows]))
  X[is.na(X)] <- 0
  X
}

fit_pooled <- function(anom, rows, coords, cfg) {
  regions <- map(set_names(TARGET_STATIONS), regions_for, coords = coords)
  feats <- imap(regions, ~ relative_features(anom, rows, .y, .x))
  st <- standardizer(do.call(rbind, feats))
  Z <- map(feats, standardize, st = st)
  fits <- map(HORIZONS, function(h) {
    Y <- map(set_names(TARGET_STATIONS), ~ `colnames<-`(targets_at(anom, rows, h, .x), TARGETS))
    ok <- map(Y, complete_rows)
    shared <- ridge_fit(do.call(rbind, map2(Z, ok, ~ .x[.y, , drop = FALSE])),
                        do.call(rbind, map2(Y, ok, ~ .x[.y, , drop = FALSE])), cfg$pool_alpha)
    map(set_names(TARGET_STATIONS), function(s) {
      X <- Z[[s]][ok[[s]], , drop = FALSE]
      dev <- ridge_fit(X, Y[[s]][ok[[s]], , drop = FALSE] - ridge_predict(shared, X), cfg$pool_alpha_dev[h])
      list(b0 = shared$b0 + dev$b0, B = shared$B + dev$B)
    })
  })
  list(regions = regions, std = st, fits = fits)
}

# ---- the final model --------------------------------------------------------------------------------

fit_field_ridge <- function(anom, rows, cfg) {
  X <- field_features(anom, rows)
  Y <- map(HORIZONS, ~ targets_at(anom, rows, .x))
  ok <- Reduce(`&`, map(Y, complete_rows))
  st <- standardizer(X[ok, ])
  Xs <- standardize(X[ok, ], st)
  list(std = st, fits = map(HORIZONS, ~ ridge_fit(Xs, Y[[.x]][ok, ], cfg$ridge_alpha[.x])))
}

# wx: cleaned training data; rows: training origin rows (see train_rows)
fit_model <- function(wx, rows, cfg = FINAL, coords = read_coords()) {
  clim <- fit_climatology(wx, cfg$clim_harmonics)
  anom <- anomalies(wx, clim)
  list(cfg = cfg, clim = clim, ridge = fit_field_ridge(anom, rows, cfg), pooled = fit_pooled(anom, rows, coords, cfg))
}

# wx_view: the data available at forecast time; origins: Date vector.
# Returns a tibble: origin, target_date, station, var, horizon, pred
predict_model <- function(model, wx_view, origins) {
  anom <- anomalies(wx_view, model$clim)
  rows <- match(format(origins), rownames(wx_view[[1]]))
  if (anyNA(rows)) stop("origin dates are not inside the supplied data")
  w <- model$cfg$weight_ridge
  Xr <- standardize(field_features(anom, rows), model$ridge$std)
  Zp <- imap(model$pooled$regions, ~ standardize(relative_features(anom, rows, .y, .x), model$pooled$std))
  map_dfr(HORIZONS, function(h) {
    ridge <- ridge_predict(model$ridge$fits[[h]], Xr)
    pooled <- do.call(cbind, imap(Zp, ~ `colnames<-`(ridge_predict(model$pooled$fits[[h]][[.y]], .x),
                                                     paste(.y, TARGETS, sep = "_"))))
    anomaly <- w * ridge + (1 - w) * pooled[, colnames(ridge)]
    target_dates <- origins + h
    clim <- map_dfr(TARGETS, ~ as_tibble(clim_predict(model$clim, target_dates, .x)[, TARGET_STATIONS, drop = FALSE]) |>
                      mutate(target_date = target_dates) |>
                      pivot_longer(-target_date, names_to = "station", values_to = "clim") |>
                      mutate(var = .x))
    as_tibble(anomaly) |>
      mutate(origin = origins, target_date = target_dates, horizon = h) |>
      pivot_longer(-c(origin, target_date, horizon), names_to = c("station", "var"), names_sep = "_",
                   values_to = "anomaly") |>
      left_join(clim, by = c("target_date", "station", "var")) |>
      transmute(origin, target_date, station, var, horizon, pred = clim + anomaly)
  })
}

# ---- validation data and the protocol backtest ---------------------------------------------------

# What the model is allowed to see in a validation file: days 1-15 of each month, cleaned, on a full
# calendar, aligned to the training stations/variables (anything missing -> NA -> feature 0).
validation_input <- function(raw, model) {
  wx <- parse_raw(raw)
  years <- range(as.integer(format(wx_dates(wx), "%Y")))
  calendar <- seq(as.Date(sprintf("%d-01-01", years[1])), as.Date(sprintf("%d-12-31", years[2])), by = "day")
  seen <- as.integer(format(calendar, "%d")) <= ORIGIN_DAY
  wx <- map(wx, function(m) {
    full <- matrix(NA_real_, length(calendar), ncol(m), dimnames = list(format(calendar), colnames(m)))
    full[rownames(m), ] <- m
    full[!seen, ] <- NA                        # never use anything after day 15
    full
  }) |> clean_wx()
  imap(model$clim, function(coef, v) {
    out <- matrix(NA_real_, length(calendar), ncol(coef), dimnames = list(format(calendar), colnames(coef)))
    shared <- intersect(colnames(wx[[v]]), colnames(out))     # NULL-safe: missing variable -> all NA
    if (length(shared)) out[, shared] <- wx[[v]][, shared]
    out
  })
}

# The 15th of every month present in a raw validation file.
validation_origins <- function(raw) as.Date(paste0(unique(format(raw_dates(raw), "%Y-%m")), "-", ORIGIN_DAY))

attach_truth <- function(pred, wx) {
  truth <- map_dfr(TARGETS, ~ as_tibble(wx[[.x]][, TARGET_STATIONS], rownames = "target_date") |>
                     pivot_longer(-target_date, names_to = "station", values_to = "y") |>
                     mutate(var = .x, target_date = as.Date(target_date)))
  pred |> left_join(truth, by = c("target_date", "station", "var")) |> mutate(err = pred - y)
}

# Leave-one-year-out backtest of the validation protocol: fit on the other years, then forecast days
# 16-20 of each month of the held-out year from days 1-15 only.
backtest_protocol <- function(wx, years = 2005:2014, cfg = FINAL, coords = read_coords()) {
  dates <- wx_dates(wx)
  map_dfr(years, function(yr) {
    t0 <- Sys.time()
    held_out <- format(dates, "%Y") == yr
    train <- map(wx, function(m) { m[held_out, ] <- NA; m })
    view <- map(wx, function(m) { m[!held_out | as.integer(format(dates, "%d")) > ORIGIN_DAY, ] <- NA; m })
    model <- fit_model(train, train_rows(dates, exclude_year = yr), cfg, coords)
    p <- predict_model(model, view, as.Date(sprintf("%d-%02d-%02d", yr, 1:12, ORIGIN_DAY))) |>
      attach_truth(wx) |> mutate(test_year = yr)
    cat(sprintf("  %d: protocol MSE %.2f  (%.0fs)\n", yr, mean(p$err^2, na.rm = TRUE),
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    p
  })
}
