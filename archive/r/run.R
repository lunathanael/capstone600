# Run the final model. From the project root:
#
#   Rscript r/run.R predict  <training.rda> <validation.rda|.csv> [out_dir] [truth.rda|.csv]
#       Fit on all training data, then forecast days 16-20 of every month in the validation file from
#       days 1-15 (later days in the file are ignored). With a truth file it also prints the MSE.
#       Writes out_dir/predictions_long.csv (2,700 rows for a full year) and predictions_wide.csv
#       (one row per target date, columns named like the raw data, e.g. "ABQ_Max.TemperatureF").
#
#   Rscript r/run.R backtest [weather.rda] [out_dir]
#       Leave-one-year-out backtest of the validation protocol: the expected MSE. ~10 min.
#
# The validation file needs the training columns ("ABQ_Max.TemperatureF", ...) with dates as row names
# (like weather.rda) or in a 'date' column. out_dir defaults to "predictions".

usage <- paste("usage: Rscript r/run.R predict <training.rda> <validation.rda|.csv> [out_dir] [truth]",
               "       Rscript r/run.R backtest [weather.rda] [out_dir]", sep = "\n")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1 || !args[1] %in% c("predict", "backtest")) stop(usage)
cmd <- args[1]; args <- args[-1]
source(file.path("r", "model.R"))

read_any <- function(path) {
  if (grepl("\\.csv$", path, ignore.case = TRUE)) {
    df <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
    if (!"date" %in% names(df)) { rownames(df) <- df[[1]]; df <- df[-1] }
    return(df)
  }
  e <- new.env()
  get(load(path, envir = e)[1], envir = e)
}

mse <- function(e) mean(e^2, na.rm = TRUE)

if (cmd == "predict") {
  if (length(args) < 2) stop(usage)
  out_dir <- if (length(args) >= 3) args[3] else "predictions"

  t0 <- Sys.time()
  train <- clean_wx(parse_raw(read_any(args[1])))
  model <- fit_model(train, train_rows(wx_dates(train)))
  cat(sprintf("fitted on %s .. %s (%.1f min)\n", min(wx_dates(train)), max(wx_dates(train)),
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))

  raw <- read_any(args[2])
  pred <- predict_model(model, validation_input(raw, model), validation_origins(raw))

  raw_name <- c(tmax = "Max.TemperatureF", tmean = "Mean.TemperatureF", tmin = "Min.TemperatureF")
  long <- pred |>
    transmute(station, variable = raw_name[var], origin = format(origin), target_date = format(target_date),
              horizon, prediction = pred) |>
    arrange(target_date, station, variable)
  wide <- long |> pivot_wider(id_cols = target_date, names_from = c(station, variable), names_sep = "_",
                              values_from = prediction)
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  write.csv(long, file.path(out_dir, "predictions_long.csv"), row.names = FALSE)
  write.csv(wide, file.path(out_dir, "predictions_wide.csv"), row.names = FALSE)
  cat(sprintf("wrote %d predictions for %d origins to %s/\n", nrow(long), n_distinct(long$origin), out_dir))

  if (length(args) >= 4) {
    scored <- attach_truth(pred, clean_wx(parse_raw(read_any(args[4]))))
    cat(sprintf("MSE vs truth: %.3f  (n = %d)\n", mse(scored$err), sum(!is.na(scored$err))))
    print(scored |> group_by(horizon) |> summarise(mse = mse(err)))
  }
}

if (cmd == "backtest") {
  path <- if (length(args) >= 1) args[1] else "weather.rda"
  out_dir <- if (length(args) >= 2) args[2] else "predictions"
  bt <- backtest_protocol(load_weather_rda(path))
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  write.csv(bt, file.path(out_dir, "backtest_protocol.csv"), row.names = FALSE)
  by_year <- bt |> group_by(test_year) |> summarise(mse = mse(err))
  cat(sprintf("\nProtocol MSE: %.2f  (SD across years %.2f)\n", mean(by_year$mse), sd(by_year$mse)))
  for (g in c("horizon", "var", "station")) {
    cat("\nby", g, ":\n")
    print(bt |> group_by(.data[[g]]) |> summarise(mse = round(mse(err), 2)) |> arrange(desc(mse)), n = Inf)
  }
}
