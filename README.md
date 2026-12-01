# STAT 600 capstone: 1–5 day airport temperature forecasting

Predict daily **max / mean / min temperature** at 15 airports, 1–5 days ahead, from daily weather at 98
airports (2005–2014).
Validation (test) year is days 1–15 of each month to predict days 16–20:

Scored by 2,700 equally weighted predictions on MSE.

**Model:** `seasonality + 0.5·per-airport ridge (all 98 stations) + 0.5·partially pooled ridge (station-relative features)`.

**Backtest Validation MSE 36.2** (leave-one-year-out, SD 4.5) vs 56.5 for seasonality.

## Run it on new data
```sh
python -m pip install -r requirements.txt
python py/run.py train weather.rda           # fit and save models/forecaster.pkl
python py/run.py predict <test file>         # forecast with the saved model
```
* `<test file>` is an `.rda` like `weather.rda`, or a `.csv` with the same columns (`ABQ_Max.TemperatureF`, ...)
* Missing stations or days are treated as "no information" and fall back toward seasonality
* Writes `predictions/predictions_long.csv` (one row per forecast) and `predictions/predictions_wide.csv`
  (one row per date)
* `--truth <file>` also prints the MSE, overall and by horizon:
  ```sh
  python py/run.py predict <test file> --truth <truth file>
  ```

To reproduce the expected MSE (leave-one-year-out over 2005–2014):
```sh
python py/run.py backtest weather.rda
```

## Overview of Model Pipeline
1. **Clean:** drop impossible values and one-day spikes. Trace precipitation (`"T"`) becomes 0.005 in, calm
   wind becomes zero, and wind is split into east and north components.
2. **Seasonality:** fit a smooth yearly curve for each station and variable and subtract it. Steps 3–4 model
   the anomaly (mean 0): how far each day is from normal.
3. **Per-airport ridge:** regress each airport's future anomaly on every station's weather today and yesterday,
   plus 15-day averages and season terms (2,092 features). λ = 3,000–30,000, larger for longer horizons.
4. **Partially pooled ridge:** regress on the airport's own weather plus average weather in 12 regions around it
   (N/E/S/W × 3 distances). All 15 airports share one set of coefficients, plus a small per-airport adjustment.
5. **Forecast:** seasonality + 0.5 x step 3 + 0.5 x step 4. Missing inputs are treated as normal (anomaly 0).

λ and the 0.5 blend weight were tuned on backtest years 2005–09 and checked on 2010–14. Details in
`archive/FINDINGS.md`.
