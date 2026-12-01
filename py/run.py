import argparse
import time
from pathlib import Path

import data
import evaluate
from config import PY_DIR
from models import Forecaster

DEFAULT_MODEL = PY_DIR.parent / "models" / "forecaster.pkl"


def train(train_path, model_path):
    start = time.time()
    wx = data.load(train_path)
    model = Forecaster().fit(wx)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    dates = data.dates_of(wx)
    print(f"fit on {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d} in {time.time() - start:.0f}s, "
          f"saved to {model_path}")


def predict(test_path, model_path, out_dir, truth_path=None):
    if not model_path.exists():
        raise SystemExit(f"no model at {model_path}: run `python py/run.py train weather.rda` first")
    model = Forecaster.load(model_path)
    raw = data.read_raw(test_path)
    pred = model.predict(data.forecast_input(raw), data.forecast_origins(raw))

    long = (pred.assign(variable=pred["var"].map(data.SHORT_TO_RAW),
                        origin=pred.origin.dt.strftime("%Y-%m-%d"),
                        target_date=pred.target_date.dt.strftime("%Y-%m-%d"))
                .rename(columns={"pred": "prediction"})
                [["station", "variable", "origin", "target_date", "horizon", "prediction"]]
                .sort_values(["target_date", "station", "variable"]))
    wide = (long.assign(column=long.station + "_" + long.variable)
                .pivot(index="target_date", columns="column", values="prediction")
                .rename_axis(columns=None).reset_index())
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "predictions_long.csv", index=False)
    wide.to_csv(out_dir / "predictions_wide.csv", index=False)
    print(f"wrote {len(long)} predictions for {long.origin.nunique()} months to {out_dir}/")

    if truth_path:
        scored = evaluate.attach_truth(pred, data.load(truth_path))
        print(f"MSE: {evaluate.mse(scored.err):.3f}  (n = {scored.err.notna().sum()})")
        print_breakdown(scored, ["horizon"])


def backtest(train_path, out_dir):
    scored = evaluate.backtest(data.to_weather(data.read_raw(train_path)))
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "backtest.csv", index=False)
    by_year = scored.groupby("test_year").err.apply(evaluate.mse)
    print(f"\nMSE: {by_year.mean():.2f}  (SD across years {by_year.std():.2f})")
    print_breakdown(scored, ["horizon", "var", "station"])


def print_breakdown(scored, groups):
    for g in groups:
        print(f"\nMSE by {g}:\n" + scored.groupby(g).err.apply(evaluate.mse).round(2).to_string())


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="fit on the training data and save the model")
    p.add_argument("train_file")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    p = commands.add_parser("predict", help="forecast a test file with the saved model")
    p.add_argument("test_file")
    p.add_argument("--truth", help="file with the true values, to print the MSE")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out", type=Path, default=Path("predictions"))

    p = commands.add_parser("backtest", help="leave-one-year-out estimate of the test MSE")
    p.add_argument("train_file")
    p.add_argument("--out", type=Path, default=Path("predictions"))

    args = parser.parse_args()
    if args.command == "train":
        train(args.train_file, args.model)
    elif args.command == "predict":
        predict(args.test_file, args.model, args.out, args.truth)
    else:
        backtest(args.train_file, args.out)


if __name__ == "__main__":
    main()
