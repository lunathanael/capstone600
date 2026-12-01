# Findings: everything for the report and slides

> Slightly out of date: these numbers come from before the `py/` cleanup. The headline (36.2) still holds;
> re-run `python py/run.py backtest weather.rda` for current numbers.

One place for every number, claim and source. Figures are in `figures/` (made by `analysis.ipynb`).
Unless noted, MSE is in °F², from the leave-one-year-out (LOYO) backtest of the exact protocol
(forecast from the 15th, 12 origins × 10 held-out years), and tuning used folds 2005–09 only.
"All origins" means scoring every day of the held-out years 2010–14 (30× more forecasts, a slightly
harder mix of origins: climatology 59.0 there vs 56.5 on the 15th).

## 1. Headline

| Model | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Overall | Skill vs climatology |
|---|---|---|---|---|---|---|---|
| Climatology (harmonic seasonal mean) | 59.8 | 60.8 | 58.0 | 51.6 | 52.2 | **56.5** | 0 % |
| Persistence (tomorrow = today) | 40.3 | 77.4 | 89.7 | 88.8 | 92.0 | 77.6 | −37 % |
| Damped anomaly (1-covariate OLS) | 32.4 | 51.8 | 53.6 | 48.8 | 50.2 | **47.4** | 16 % |
| Ridge alone | 18.1 | 32.0 | 40.9 | 44.8 | 48.2 | 36.8 | 35 % |
| **Final 50/50 blend** | **16.7** | **31.2** | **41.2** | **44.0** | **48.0** | **36.2** | **36 %** |

* By year: 31.6 (2014) to 44.8 (2012), SD 4.5. Expect the validation score anywhere in ~30–45 from the year alone.
* By variable: tmax 48.0, tmean 30.4, tmin 30.3. By airport: DEN 59, DLH 57, TVC 49 … LAX 19, EYW 10.
* By month: Jan 56, Feb 51, Mar 52 … Jul 19, Aug 19 (winter anomalies are ~2× summer's).
* Scoring weights every prediction equally, so each horizon is 1/5 of the score; but days 3–5 carry 74 % of the
  squared error (day 1 only 9 %). Models are fit per horizon, so the weighting doesn't change any coefficient;
  per-horizon blend weights were checked and gain 0.02.

## 2. Data and EDA (`report_cleaning`, `report_seasonal_cycle`, `report_error_budget`, `report_acf`, `report_upstream_maps`, `report_dtw_drivers`)

* Cleaning removed 174 values: 139 out of physical range (tmax 621207, wind 1000 mph, cloud −398), 22 isolated
  one-day temperature spikes > 30 °F, 13 impossible temperature triplets. `"T"` precip → 0.005 in;
  `WindDirDegrees = −1` = calm (u = v = 0). LCK precipitation is 0 on all 3,652 days (harmless: zero coefficient).
* tmean = round-half-up((tmax+tmin)/2) on 94–99 % of days; the model reproduces the resulting +0.21 °F offset.
* A 3-harmonic regression per (airport, variable) captures the seasonal cycle; everything is modelled as anomalies.
* Anomalies decay fast: median day-1 autocorrelation of tmean anomaly 0.72, day-3 0.28, so persistence can't carry days 3–5.
* Tomorrow's anomaly sits upstream (west/northwest) today, and the source moves further west with horizon.
  Pressure dipoles, dewpoint and southerly wind all carry signal beyond temperature.

## 3. How the model was chosen (`report_ols_to_ridge`, `report_local_vs_global`, `report_partial_pooling`, `report_variants`, `report_blend`)

Mean MSE over horizons, folds 2010–14, all origins (λ tuned on 2005–09):

| Design | Day 1 | Day 3 | Day 5 | Mean |
|---|---|---|---|---|
| OLS / ridge on own airport only | 23.9 | 50.6 | 56.0 | 45.4 |
| + 20 nearest stations | 16.9 | 48.0 | 55.9 | 42.0 |
| Per-airport ridge, all 98 stations (2,092 features) | 17.5 | 44.6 | 55.4 | 40.4 |
| Station-relative features, one pooled model | 18.8 | 46.1 | 55.3 | 41.4 |
| Station-relative features, partial pooling | 16.4 | 45.0 | 55.2 | 40.2 |
| **Final: 50/50 of the two best** | 16.3 | 44.1 | 54.9 | **39.6** |

* OLS on the full field overfits badly (2,092 features, ~3,300 days); ridge with λ by horizon fixes it
  (effective df ≈ 395 on day 1 down to ≈ 95 on day 5).
* Day 1 is local; days 3+ need the whole map. Sharing coefficients across airports pays only when partial
  (each airport shrunk toward the pooled fit; optimal shrinkage grows with horizon).
* Variants that did not beat plain ridge (mean MSE; reference ridge 40.36): weighted LS by month 40.51, winsorized
  features 40.49, hinge terms 40.53, PCR 41.28, seasonally varying coefficients 41.98. Ridge on the top-200
  LightGBM-screened features 39.68 (screening saw 2005–09; not shipped). LightGBM itself: screening only.
* Blend weight 0.5 chosen on 2005–09; the blend beats either component in every held-out year.

## 4. How good is that? Operational forecasts and a surrogate Bayes floor (`report_benchmarks`)

All origins, folds 2010–14 (MSE):

| | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Mean |
|---|---|---|---|---|---|---|
| Climatology | 59.0 | 59.0 | 58.9 | 59.0 | 59.0 | 59.0 |
| Ridge trained on 1 year | 25.6 | 41.1 | 51.5 | 55.9 | 57.4 | 46.3 |
| **Final model** | **16.3** | **31.3** | **44.1** | **51.5** | **54.9** | **39.6** |
| Ridge trained on 9 years | 17.3 | 31.7 | 43.9 | 51.1 | 54.3 | 39.6 |
| Linear floor, unlimited data (Gaussian surrogate) | 12.5 | 22.0 | 29.5 | 33.2 | 34.8 | 26.4 |
| NWS operational, ~2006 (approx., see below) | 9.0 | 13.2 | 18.2 | 25.1 | 30.4 | 19.2 |

The final model closes 59 % of the climatology → linear-floor gap (all origins; ≈ 64 % on the protocol scale).

**Operational forecasts (same era as the data).** Station-level NWS max/min forecasts, MAE read off published
charts, converted with MSE ≈ (π/2)·MAE² (assumes normal errors; heavier tails → true MSE ~10–20 % higher):
day 1 MAE ≈ 2.3–2.6 °F (MSE ≈ 9), day 2 ≈ 2.8–3.2 (≈ 13), day 4 ≈ 3.7–4.4 (≈ 25), day 5 ≈ 4.0–4.8 (≈ 30).
They use NWP physics fed by global upper-air, satellite and radar data, which these surface summaries can't match;
modern AI models (GraphCast, GenCast) match or beat ECMWF's deterministic model but are verified on gridded
reanalysis, not station max/min, so there is no like-for-like number.
A comparable student project (linear regression on 2 past days at one station, Stanford CS229 2016) got RMSE
5.0–5.4 °F for days 1–5, vs our day-1 RMSE ≈ 4.1 °F on harder continental airports.

**Surrogate Bayes floor.** If the anomalies are jointly Gaussian, the Bayes predictor is linear in the features,
so the floor is the error of the best linear predictor with unlimited data (all origins, folds 2010–14):

| Estimate | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 |
|---|---|---|---|---|---|
| Gaussian floor: residual variance RSS/(n − p) of the all-data OLS fit | 12.5 | 22.0 | 29.6 | 33.2 | 34.8 |
| Ridge trained on 9 years (what the data allows) | 17.3 | 31.7 | 43.9 | 51.1 | 54.3 |
| Ridge trained on 1 year | 25.6 | 41.1 | 51.5 | 55.9 | 57.4 |
| Final model | 16.3 | 31.3 | 44.1 | 51.5 | 54.9 |

* The Gaussian floor is optimistic (a lower bracket): it treats overlapping 15-day windows as independent, so the
  in-sample fit absorbs some noise.
* The learning curve is still falling on day 1 (extrapolates to ≈ 13 with unlimited data) but is flat on days 3–5
  (1 → 9 years only moved day 5 from 57.4 to 54.3): more years of the same data would not close that gap.
* On the protocol scale this puts an optimistic floor near **25** and a realistic, data-limited one near **32–34**;
  at 36.2 the model has closed ~60–65 % of the climatology → floor gap. What is left is mostly days 1–2.
* A third estimate (out-of-sample OLS corrected by the random-design factor (n−p−1)/(n−1)) gave numbers *above*
  what ridge achieves, because autocorrelated, overlapping samples break its iid assumption, so it was discarded.

Talking point: *even the optimistic linear floor sits above operational forecasts on every day*, so no model built
from daily surface summaries could match them; and flexible models (LightGBM, hinge terms, seasonal coefficients)
found no extra signal.

## 5. Diagnostics (course: *Diagnostics*, *Prediction*) (`report_loo_vs_loyo`)

No bugs found; nothing to fix. Backtest residuals of the final model are over all 10 years and every origin;
design-matrix checks use the per-airport ridge component.

* **Bias:** −0.01 to −0.03 °F by horizon (SE 0.06–0.21); no station × variable bias beyond |t| = 0.4; monthly
  biases within ±0.2 °F. Subtracting each station's bias, estimated on the other years, makes MSE *worse*.
* **Calibration:** slope of actual on predicted anomaly 1.03 (day 1), 1.04, 1.07, 0.99, 0.90 (day 5); rescaling
  by an other-years slope gains ≤ 0.04. The ridge shrinkage is about right.
* **Multicollinearity (VIF):** as plain OLS the design is badly conditioned: median VIF 37, 86 % of features > 10,
  34 % > 100; worst families are 15-day mean pressure (median VIF ≈ 4,200), temperature today/yesterday (≈ 1,100)
  and pressure today/yesterday (≈ 650), because neighbouring airports move together. Two columns are constant
  (LCK precipitation, lags 0 and 1). Ridge removes the problem: effective df 395 (day 1) to 95 (day 5); ridge-VIF ≤ 0.3.
* **λ by leave-one-out (PRESS) / GCV vs whole-year CV:** the closed-form iid criteria pick λ = 1,000–3,000 at every
  horizon and promise MSE 16.0 / 29.0 / 39.7 / 46.2 / 49.2. Leaving out whole years picks 3,000–30,000, and at the
  LOO-chosen λ the actual held-out-year error is 17.4 / 32.2 / 45.0 / 53.4 / 57.9 vs 17.5 / 32.2 / 44.6 / 52.1 / 55.4
  at the tuned λ. Overlapping, autocorrelated days leak through iid LOO, so it under-shrinks and is optimistic by
  3–5 MSE; using it would have cost ≈ 0.8 overall. This is the case for year-blocked CV.
* **Coefficient stability across the 10 LOYO training sets:** ridge coefficients correlate 0.95 (day 1) / 0.91
  (day 5) fold to fold and the 20 largest keep their sign 100 % of the time; OLS: 0.66 / 0.68.
  The largest day-1 coefficients for DTW tmax are today's highs at RFD, MSN, DSM, ORD, GRB, MKE, MSP
  (+0.19 to +0.24 ± 0.01): the airports upwind (west/northwest) of Detroit.
* **Influence:** leverage averages 0.11 (= df/n), max 0.30; the top Cook's-distance days are ordinary sharp winter
  changes, not data errors.
* **Worst errors are real weather:** Denver's arctic outbreaks (2014-11-12 tmax 6 °F vs forecast 55; 2011-02-01;
  2014-02-05). Errors > 20 °F are 0.8 % of forecasts but 12 % of the squared error.
* **tmean coherence:** predicted tmean sits +0.21 °F above the mean of predicted tmax and tmin, exactly the
  rounding offset in the data.

## 6. Features tried after the main study (not shipped)

Added to the per-airport ridge (all origins, λ tuned on 2005–09, MSE on 2010–14):

| Variant | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Mean | Δ |
|---|---|---|---|---|---|---|---|
| Base ridge | 17.31 | 31.73 | 43.87 | 51.09 | 54.28 | 39.66 | |
| + snowpack proxy, all 98 airports | 19.06 | 32.73 | 44.07 | 51.31 | 54.68 | 40.37 | +0.71 |
| + snowpack proxy, snowy target airports | 17.34 | 31.80 | 43.93 | 51.16 | 54.31 | 39.71 | +0.05 |
| + temperature advection, today | 17.01 | 31.53 | 43.84 | 51.14 | 54.31 | 39.57 | −0.09 |

* **Snow cover:** a degree-day snowpack (snowfall on snow days minus 0.05 in per °F above 32) run over the 15-day
  window. It hurts in every version, even scored on winter only: snow older than 15 days is invisible to the
  protocol, and the 15-day mean temperature already carries "it has been cold".
* **Advection:** regional mean wind × gradient of a plane fit to tmean / dpmean at airports within 900 km. A
  product of inputs, so ridge can't build it from the raw features. It improved every held-out year
  (−0.03 to −0.13), all on days 1–2, but by ≈ 0.05 on the blend. Not worth porting to R the day before the freeze.
* Online-model ideas already in the model: regional pooling of stations (NWS MOS practice) = our partial pooling;
  blending models (National Blend of Models) = our 50/50 blend. Rejected: GraphCast-style inverse-variance loss
  weighting (the score is raw MSE; month weighting already failed), climate indices (not in the validation data).

## 7. Validation-year results (fill in after 12/7)

* Validation MSE: ___ (expected 36.2; backtest years ranged 31.6–44.8).
* By horizon / variable / airport: ___
* What went right / wrong: ___

## Sources

* Ruth, Glahn, Dagostaro & Gilbert (2009), *The Performance of MOS in the Digital Age*, Weather and Forecasting 24,
  Figs. 3–4. https://www.weather.gov/media/mdl/Ruth2009ThePerformance_rev.pdf
* Schenk (2006), *Performance of Three Forecast Systems at Selected MOS and Non-MOS Stations*, MDL Office Note 06-01,
  Fig. 2. https://repository.library.noaa.gov/view/noaa/6491/noaa_6491_DS1.pdf
* Holmstrom, Liu & Vo (2016), *Machine Learning Applied to Weather Forecasting*, Stanford CS229, Table III.
  http://cs229.stanford.edu/proj2016/report/HolmstromLiuVo-MachineLearningAppliedToWeatherForecasting-report.pdf
* Lam et al. (2023), *GraphCast*, https://arxiv.org/abs/2212.12794; record-extremes comparison of AI models vs
  ECMWF HRES, https://arxiv.org/abs/2508.15724
* Course notes: `../04_diagnostics.pdf` (leverage, Cook's distance, VIF), `../05_prediction.pdf` (ridge, effective
  df, PRESS / leave-one-out).
