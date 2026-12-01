# Archive: the analysis behind the model

Not needed to run the model (that is `py/` at the top level). Kept for the report and slides, and so
every number can be reproduced.

```
FINDINGS.md        every result, number and source for the report / slides
analysis.ipynb     EDA -> model choice -> final model -> benchmarks -> diagnostics (outputs saved; readable as is)
wx/                Python package behind the notebook: every forecaster tried, backtests, charts
  data.py            load + clean, climatology, validation-file handling
  models.py          features, every forecaster tried, final_model()
  evaluate.py        leave-one-year-out backtests, experiment registry, Bayes floor, diagnostics
  report.py          every chart/table in the notebook
  __main__.py        command line: predict / backtest / research / analysis
requirements.txt   full environment for wx/ and the notebook (sklearn, lightgbm, matplotlib, jupyter, ...)
r/                 the final model in R (dplyr, tidyr, purrr); same model as py/, predictions differ slightly
r_extras/          helper for loading Python exports in R
notebooks/         early working notebooks (written against an older layout; not maintained)
make_stations.py   where py/stations.csv came from: airport coordinates looked up in OurAirports
```

## Re-running the analysis
`wx` still reads `weather.rda` and writes caches (`data/`) and charts (`figures/`) at the project root
(both gitignored). From this `archive/` folder:
```sh
python -m pip install -r requirements.txt
python -m wx research     # every backtest the notebook reads (~1 h from scratch; cached after)
python -m wx analysis     # Bayes-floor surrogate, diagnostics, feature trials (~10 min)
jupyter lab analysis.ipynb
```
R version, also from this `archive/` folder: `Rscript r/run.R predict ../weather.rda <test file> predictions`.
