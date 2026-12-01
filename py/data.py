import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import ORIGIN_DAY, TARGETS

RAW_TO_SHORT = {
    "Max.TemperatureF": "tmax", "Mean.TemperatureF": "tmean", "Min.TemperatureF": "tmin",
    "Max.Dew.PointF": "dpmax", "MeanDew.PointF": "dpmean", "Min.DewpointF": "dpmin",
    "Max.Humidity": "hmax", "Mean.Humidity": "hmean", "Min.Humidity": "hmin",
    "Max.Sea.Level.PressureIn": "pmax", "Mean.Sea.Level.PressureIn": "pmean",
    "Min.Sea.Level.PressureIn": "pmin", "Max.VisibilityMiles": "vismax",
    "Mean.VisibilityMiles": "vismean", "Min.VisibilityMiles": "vismin",
    "Max.Wind.SpeedMPH": "wmax", "Mean.Wind.SpeedMPH": "wmean", "Max.Gust.SpeedMPH": "gust",
    "PrecipitationIn": "precip", "CloudCover": "cloud", "WindDirDegrees": "wdir",
}
SHORT_TO_RAW = {short: raw for raw, short in RAW_TO_SHORT.items()}

TRACE_PRECIP = 0.005        # inches, raw data has trace precipitation as "T"

# handpicked physically possible ranges
BOUNDS = dict(
    tmax=(-50, 125), tmean=(-50, 125), tmin=(-50, 125),
    dpmax=(-60, 90), dpmean=(-60, 90), dpmin=(-60, 90),
    hmax=(0, 100), hmean=(0, 100), hmin=(0, 100),
    pmax=(27.5, 31.5), pmean=(27.5, 31.5), pmin=(27.5, 31.5),
    vismax=(0, 20), vismean=(0, 20), vismin=(0, 20),
    wmax=(0, 80), wmean=(0, 60), gust=(0, 120),
    precip=(0, 15), cloud=(0, 8), wdir=(0, 360),
)
TRIPLET_SPIKE_F = 15
ONE_DAY_SPIKE_F = 30


def read_raw(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        df = df.set_index("date" if "date" in df.columns else df.columns[0])
    else:
        import pyreadr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = next(iter(pyreadr.read_r(str(path)).values()))
        for col in ("date", "rownames"):
            if col in df.columns:
                df = df.set_index(col)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index), name="date")
    return df


def to_weather(raw):
    calendar = pd.date_range(raw.index.min(), raw.index.max(), freq="D", name="date")
    parts = raw.columns.str.extract(r"^([^_]+)_(.*)$")
    cols = pd.DataFrame({"name": raw.columns, "station": parts[0].values,
                         "var": parts[1].map(RAW_TO_SHORT).values}).dropna()
    stations = sorted(cols.station.unique())

    def as_number(x):
        x = x.astype(str).str.strip().replace("T", str(TRACE_PRECIP))
        return pd.to_numeric(x, errors="coerce").to_numpy()

    return {var: pd.DataFrame({s: as_number(raw[name]) for name, s in zip(g.name, g.station)}, index=raw.index)
                   .reindex(index=calendar, columns=stations)
            for var, g in cols.groupby("var")}


def dates_of(wx):
    return next(iter(wx.values())).index


def clean(wx):
    wx = dict(wx)
    calm = wx["wdir"] == -1
    wx["wdir"] = wx["wdir"].mask(calm)

    for var, (lo, hi) in BOUNDS.items():
        if var in wx:
            wx[var] = wx[var].mask((wx[var] < lo) | (wx[var] > hi))

    # when tmax/tmean/tmin collide, drop whichever is out of line with nearby days
    tmax, tmean, tmin = wx["tmax"], wx["tmean"], wx["tmin"]
    bad = (tmin > tmax) | (tmean > tmax + 1) | (tmean < tmin - 1) | ((tmean - (tmax + tmin) / 2).abs() > 8)
    for var in TARGETS:
        x = wx[var]
        median5 = x.rolling(5, center=True, min_periods=2).median()
        wx[var] = x.mask(bad & ((x - median5).abs() > TRIPLET_SPIKE_F))

    for var in TARGETS:
        x = wx[var]
        up, down = x - x.shift(1), x - x.shift(-1)
        spike = (np.sign(up) == np.sign(down)) & (up.abs() > ONE_DAY_SPIKE_F) & (down.abs() > ONE_DAY_SPIKE_F)
        wx[var] = x.mask(spike)

    radians = wx["wdir"] * np.pi / 180          # wdir is where the wind blows from, hence the minus signs
    wx["u"] = (-wx["wmean"] * np.sin(radians)).mask(calm, 0.0)
    wx["v"] = (-wx["wmean"] * np.cos(radians)).mask(calm, 0.0)
    return wx


def load(path):
    return clean(to_weather(read_raw(path)))


def forecast_input(raw):
    """Days after the 15th are masked before cleaning to prevent leakage"""
    wx = to_weather(raw)
    years = dates_of(wx).year
    calendar = pd.date_range(f"{years.min()}-01-01", f"{years.max()}-12-31", freq="D", name="date")
    hidden = calendar.day > ORIGIN_DAY
    full = {}
    for var, m in wx.items():
        m = m.reindex(calendar)
        m.loc[hidden] = np.nan
        full[var] = m
    return clean(full)


def forecast_origins(raw):
    return pd.DatetimeIndex([pd.Timestamp(p.year, p.month, ORIGIN_DAY) for p in raw.index.to_period("M").unique()])
