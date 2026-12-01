import time

import numpy as np
import pandas as pd

import features as F
from config import ORIGIN_DAY, STATIONS_CSV, TARGET_STATIONS, TARGETS, Params
from data import clean, dates_of
from models import Forecaster


def mse(err):
    return float(np.nanmean(np.asarray(err) ** 2))


def attach_truth(pred, wx):
    truth = pd.concat([wx[v][TARGET_STATIONS].rename_axis("target_date").reset_index()
                       .melt(id_vars="target_date", var_name="station", value_name="y").assign(var=v)
                       for v in TARGETS])
    out = pred.merge(truth, on=["target_date", "station", "var"], how="left")
    return out.assign(err=out.pred - out.y)


def hide(wx, days):
    return {v: m.mask(np.broadcast_to(days[:, None], m.shape)) for v, m in wx.items()}


def backtest(raw_wx, years=range(2005, 2015), params=Params()):
    """Leave-one-year-out, similar to test protocol. Hides before cleaning, like predict"""
    coords = pd.read_csv(STATIONS_CSV)
    truth = clean(raw_wx)
    dates = dates_of(raw_wx)
    out = []
    for year in years:
        start = time.time()
        test_year = dates.year == year
        train = clean(hide(raw_wx, test_year))
        model = Forecaster(params).fit(train, F.training_rows(dates, exclude_year=year), coords)
        seen = clean(hide(raw_wx, ~test_year | (dates.day > ORIGIN_DAY)))
        origins = pd.DatetimeIndex([pd.Timestamp(year, month, ORIGIN_DAY) for month in range(1, 13)])
        scored = attach_truth(model.predict(seen, origins), truth).assign(test_year=year)
        print(f"  {year}: MSE {mse(scored.err):.2f}  ({time.time() - start:.0f}s)", flush=True)
        out.append(scored)
    return pd.concat(out, ignore_index=True)
