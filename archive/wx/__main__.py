"""Command line (run from the project root):

  python -m wx predict <training.rda> <validation.rda|.csv> [out_dir] [truth.rda|.csv]
      Same as `Rscript r/run.R predict ...`: fit the final model on the training file, forecast days 16-20
      of every month in the validation file from days 1-15, write out_dir/predictions_long.csv and
      predictions_wide.csv (default out_dir: predictions_py). With a truth file, also print the MSE.
  python -m wx backtest            leave-one-year-out protocol backtest of the final model (expected MSE)
  python -m wx research [group]    fill the backtest cache the notebook reads
  python -m wx analysis            Bayes-floor surrogate, diagnostics, feature trials
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, evaluate, models
from .data import clean, load_weather, parse_raw, read_any, validation_input

RAW_NAME = {"tmax": "Max.TemperatureF", "tmean": "Mean.TemperatureF", "tmin": "Min.TemperatureF"}


def predict(train_path, valid_path, out_dir="predictions_py", truth_path=None):
    t0 = time.time()
    train, _ = clean(parse_raw(read_any(train_path)))
    model = models.final_model().fit(train, evaluate.train_origins(train, exclude_year=None))
    print(f"fitted on {train.index.min():%Y-%m-%d} .. {train.index.max():%Y-%m-%d} ({(time.time() - t0) / 60:.1f} min)")
    raw = read_any(valid_path)
    view, origins = validation_input(raw, train.columns)
    pred = model.predict(view, origins)
    long = (pred.assign(variable=pred["var"].map(RAW_NAME), origin=pred.origin.dt.strftime("%Y-%m-%d"),
                        target_date=pred.target_date.dt.strftime("%Y-%m-%d"))
            .rename(columns={"pred": "prediction"})
            [["station", "variable", "origin", "target_date", "horizon", "prediction"]]
            .sort_values(["target_date", "station", "variable"]))
    wide = long.assign(col=long.station + "_" + long.variable).pivot(index="target_date", columns="col",
                                                                       values="prediction").reset_index()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "predictions_long.csv", index=False)
    wide.to_csv(out / "predictions_wide.csv", index=False)
    print(f"wrote {len(long)} predictions for {len(origins)} origins to {out}/")
    if truth_path:
        truth, _ = clean(parse_raw(read_any(truth_path)))
        scored = evaluate.attach_truth(pred, truth)
        print(f"MSE vs truth: {np.mean(scored.err ** 2):.3f}  (n = {scored.err.notna().sum()})")
        print(scored.groupby("horizon").err.apply(lambda e: np.mean(e ** 2)).round(2).to_string())


def backtest():
    bt = evaluate.cached_backtest("final_protocol", models.final_model, load_weather(), eval_origins="protocol")
    by_year = evaluate.score(bt, by=["test_year"])["mse"]
    print(f"Protocol MSE: {by_year.mean():.2f}  (SD across years {by_year.std():.2f})"
          f"   [cached at data/processed/backtests/final_protocol.parquet; delete it to recompute]")
    for g in ("horizon", "var", "station"):
        print(f"\nby {g}:\n" + evaluate.score(bt, by=[g])["mse"].round(2).sort_values(ascending=False).to_string())


cmd, *rest = sys.argv[1:] or ["help"]
if cmd == "predict" and len(rest) >= 2:
    predict(*rest[:4])
elif cmd == "backtest":
    backtest()
elif cmd == "research":
    evaluate.run_experiments(rest or evaluate.GROUPS)
elif cmd == "analysis":
    for f in (evaluate.linear_floor, evaluate.diagnostics, evaluate.feature_trials):
        print(f"{f.__name__} ...", flush=True)
        f()
else:
    print(__doc__, "\nresearch groups:", " ".join(evaluate.GROUPS))
