"""Data: read the .rda, clean it, and fit the seasonal climatology.

    load_weather()      raw weather.rda -> cleaned `wide` frame (cached as parquet)
    clean(), parse_raw() stateless cleaning rules (identical rules in r/model.R)
    Climatology         3-harmonic regression per (station, var); anomalies = obs - climatology

`wide`: complete daily DatetimeIndex `date`, MultiIndex columns (station, var), float values.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

from . import config


# ==================================================================================================
# clean
#   Parse the raw R data.frame into a tidy numeric 'wide' frame and remove bad values.
#
#   Data model used throughout the package
#   --------------------------------------
#   ``wide``: DataFrame indexed by a complete daily DatetimeIndex named ``date``, with
#   MultiIndex columns ``(station, var)`` using the short var names in ``config.RAW_TO_SHORT``
#   (plus derived vars below). All values are float.
#
#   Derived variables
#   -----------------
#   * ``ev_fog, ev_rain, ev_snow, ev_thunder, ev_hail`` : 0/1 flags parsed from ``Events``
#   * ``precip`` : 'T' (trace) mapped to ``TRACE_PRECIP`` inches
#   * ``u, v``   : mean-wind vector components (mph), from ``wmean`` and ``wdir``
#                  (meteorological convention: u>0 is wind blowing toward the east)
#
#   All functions are stateless so they can be applied unchanged to the validation data.
# ==================================================================================================

TRACE_PRECIP = 0.005
EVENT_FLAGS = {"Fog": "ev_fog", "Rain": "ev_rain", "Snow": "ev_snow",
               "Thunderstorm": "ev_thunder", "Hail": "ev_hail"}

# physically plausible ranges; anything outside -> NaN
BOUNDS = {
    "tmax": (-50, 125), "tmean": (-50, 125), "tmin": (-50, 125),
    "dpmax": (-60, 90), "dpmean": (-60, 90), "dpmin": (-60, 90),
    "hmax": (0, 100), "hmean": (0, 100), "hmin": (0, 100),
    "pmax": (27.5, 31.5), "pmean": (27.5, 31.5), "pmin": (27.5, 31.5),
    "vismax": (0, 20), "vismean": (0, 20), "vismin": (0, 20),
    "wmax": (0, 80), "wmean": (0, 60), "gust": (0, 120),
    "precip": (0, 15), "cloud": (0, 8), "wdir": (0, 360),
}


def parse_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw R data.frame (columns like 'DTW_Max.TemperatureF') -> numeric wide frame."""
    pieces = {}
    for col in raw.columns:
        station, rawvar = col.split("_", 1)
        var = config.RAW_TO_SHORT.get(rawvar)
        if var is None:
            continue
        s = raw[col]
        if var == "events":
            txt = s.astype("string").fillna("")
            for key, name in EVENT_FLAGS.items():
                pieces[(station, name)] = txt.str.contains(key).astype(float)
            continue
        if var == "precip":
            s = s.astype("string").str.strip().replace({"T": str(TRACE_PRECIP)})
        pieces[(station, var)] = pd.to_numeric(s.astype("string"), errors="coerce").astype(float)

    wide = pd.DataFrame(pieces, index=raw.index)
    wide.columns = pd.MultiIndex.from_tuples(wide.columns, names=["station", "var"])
    wide = wide.sort_index(axis=1)
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    # guarantee a complete daily calendar so .shift() == calendar lag
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D", name="date")
    return wide.reindex(full)


def _add_wind_components(wide: pd.DataFrame, calm: pd.DataFrame) -> pd.DataFrame:
    spd = wide.xs("wmean", axis=1, level="var")
    rad = np.deg2rad(wide.xs("wdir", axis=1, level="var"))
    u = (-spd * np.sin(rad)).mask(calm, 0.0)
    v = (-spd * np.cos(rad)).mask(calm, 0.0)
    u.columns = pd.MultiIndex.from_product([u.columns, ["u"]], names=["station", "var"])
    v.columns = pd.MultiIndex.from_product([v.columns, ["v"]], names=["station", "var"])
    return pd.concat([wide, u, v], axis=1).sort_index(axis=1)


def clean(wide: pd.DataFrame, spike_tol: float = 15.0, isolated_tol: float = 30.0,
          verbose: bool = False):
    """Remove impossible / inconsistent values.

    0. ``wdir == -1`` means calm/variable: wdir -> NaN, u = v = 0 (not logged as an error).
    1. Out-of-range values (``BOUNDS``) -> NaN.
    2. Temperature triplets violating tmin <= tmean <= tmax or tmean ~ (tmax+tmin)/2 (+-8F):
       the member(s) deviating > ``spike_tol`` F from their centred 5-day rolling median
       are set to NaN (catches e.g. tmean=0 or tmax=0 glitches).
    3. Isolated one-day temperature spikes: value differs from BOTH the previous and next
       day by > ``isolated_tol`` F in the same direction (e.g. TUS tmin=26F in July).
       Conservative on purpose -- 25F one-day spikes are frequently real (chinooks, fronts).

    Returns (clean_wide, log) where log lists every removed value and why.
    """
    wide = wide.copy()
    logs = []
    wd = wide.xs("wdir", axis=1, level="var")
    calm = wd == -1
    wide.loc[:, [(s, "wdir") for s in wd.columns]] = wd.mask(calm).to_numpy()

    # 1. bounds
    for var, (lo, hi) in BOUNDS.items():
        cols = [c for c in wide.columns if c[1] == var]
        if not cols:
            continue
        sub = wide[cols]
        bad = sub.notna() & ((sub < lo) | (sub > hi))
        if bad.to_numpy().any():
            logs.append(_log(sub, bad, f"out_of_range[{lo},{hi}]"))
            wide[cols] = sub.mask(bad)

    # 2. temperature internal consistency
    stations = wide.columns.get_level_values("station").unique()
    for st in stations:
        if not all((st, t) in wide.columns for t in config.TARGETS):
            continue
        tx, tm, tn = (wide[(st, t)] for t in ("tmax", "tmean", "tmin"))
        incons = (tn > tx) | (tm > tx + 1) | (tm < tn - 1) | ((tm - (tx + tn) / 2).abs() > 8)
        if not incons.any():
            continue
        for t, s in zip(("tmax", "tmean", "tmin"), (tx, tm, tn)):
            med = s.rolling(5, center=True, min_periods=2).median()
            spike = incons & ((s - med).abs() > spike_tol)
            if spike.any():
                sub = wide[[(st, t)]]
                logs.append(_log(sub, spike.to_frame((st, t)).reindex(columns=sub.columns), "temp_inconsistent_spike"))
                wide.loc[spike, (st, t)] = np.nan

    # 3. isolated spikes
    for t in config.TARGETS:
        cols = [c for c in wide.columns if c[1] == t]
        x = wide[cols]
        a, b = x - x.shift(1), x - x.shift(-1)
        spike = (np.sign(a) == np.sign(b)) & (a.abs() > isolated_tol) & (b.abs() > isolated_tol)
        if spike.to_numpy().any():
            logs.append(_log(x, spike, "temp_isolated_spike"))
            wide[cols] = x.mask(spike)

    wide = _add_wind_components(wide, calm)
    log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(
        columns=["date", "station", "var", "value", "reason"])
    if verbose:
        print(log.groupby(["reason", "var"]).size().to_string())
    return wide, log


def _log(sub: pd.DataFrame, bad: pd.DataFrame, reason: str) -> pd.DataFrame:
    s = sub.where(bad).stack(["station", "var"]).dropna()
    out = s.rename("value").reset_index()
    out["reason"] = reason
    return out


# ==================================================================================================
# climatology
#   Smooth seasonal climatology via harmonic regression, fit per (station, var) column.
#
#       y(t) = a0 + sum_k [ a_k cos(2 pi k t / P) + b_k sin(2 pi k t / P) ]   (+ optional linear trend)
#
#   with t in days and P = 365.2425, so leap years are handled without a day-of-year hack.
#   Ports directly to R as lm(y ~ cos1 + sin1 + ... ) per column.
# ==================================================================================================

YEAR = 365.2425
_EPOCH = pd.Timestamp("2000-01-01")


def seasonal_design(dates: pd.DatetimeIndex, n_harmonics: int = 3, trend: bool = False) -> np.ndarray:
    t = (pd.DatetimeIndex(dates) - _EPOCH).days.to_numpy(dtype=float)
    cols = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        w = 2 * np.pi * k * t / YEAR
        cols += [np.cos(w), np.sin(w)]
    if trend:
        cols.append((t - 5479.0) / YEAR)  # years since ~2015-01-01
    return np.column_stack(cols)


class Climatology:
    def __init__(self, n_harmonics: int = 3, trend: bool = False):
        self.n_harmonics = n_harmonics
        self.trend = trend
        self.coef_: pd.DataFrame | None = None

    def fit(self, wide: pd.DataFrame) -> "Climatology":
        rows = wide.notna().any(axis=1).to_numpy()   # drop blanked rows (e.g. held-out year)
        D = seasonal_design(wide.index[rows], self.n_harmonics, self.trend)
        Y = wide.to_numpy(dtype=float)[rows]
        coef = np.full((D.shape[1], Y.shape[1]), np.nan)
        mask = ~np.isnan(Y)
        full = mask.all(axis=0)
        if full.any():  # fast path: one lstsq for every complete column
            coef[:, full] = np.linalg.lstsq(D, Y[:, full], rcond=None)[0]
        for j in np.where(~full)[0]:
            m = mask[:, j]
            if m.sum() > D.shape[1] * 5:
                coef[:, j] = np.linalg.lstsq(D[m], Y[m, j], rcond=None)[0]
        self.coef_ = pd.DataFrame(coef, columns=wide.columns)
        return self

    def predict(self, dates) -> pd.DataFrame:
        dates = pd.DatetimeIndex(dates)
        D = seasonal_design(dates, self.n_harmonics, self.trend)
        return pd.DataFrame(D @ self.coef_.to_numpy(), index=dates, columns=self.coef_.columns)

    def anomalies(self, wide: pd.DataFrame) -> pd.DataFrame:
        return wide - self.predict(wide.index)[wide.columns].to_numpy()


# ==================================================================================================
# io
#   Loading the .rda, caching, wide<->long reshaping, and exports for the R side.
# ==================================================================================================

def read_rda(path: str | Path = config.RAW_RDA, obj: str | None = None) -> pd.DataFrame:
    """Read an R data.frame from .rda/.rds. Row names (e.g. '2005-1-1') become the date index."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pyreadr.read_r(str(path))
    df = res[obj] if obj is not None else next(iter(res.values()))
    df = df.copy()
    if "rownames" in df.columns:  # pyreadr sometimes surfaces row names as a column
        df = df.set_index("rownames")
    try:
        df.index = pd.to_datetime(df.index)
    except (ValueError, TypeError):
        raise ValueError("Could not parse row names as dates; pass a frame with a date index.")
    return df


def load_weather(path: str | Path = config.RAW_RDA, use_cache: bool = True,
                 return_log: bool = False):
    """Raw .rda -> cleaned wide frame (see wx.clean for the data model). Cached as parquet."""
    cache = config.PROCESSED_DIR / f"{Path(path).stem}_clean_long.parquet"
    log_cache = config.PROCESSED_DIR / f"{Path(path).stem}_clean_log.parquet"
    if use_cache and cache.exists():
        wide = to_wide(pd.read_parquet(cache))
        log = pd.read_parquet(log_cache) if log_cache.exists() else None
    else:
        wide, log = clean(parse_raw(read_rda(path)))
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        to_long(wide).to_parquet(cache, index=False)
        log.to_parquet(log_cache, index=False)
    return (wide, log) if return_log else wide


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """wide (date x (station,var)) -> tidy long: one row per (date, station), one column per var."""
    long = wide.stack("station").reset_index()
    long.columns.name = None
    return long


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    vars_ = [c for c in long.columns if c not in ("date", "station")]
    wide = long.set_index(["date", "station"])[vars_].unstack("station")
    wide.columns = wide.columns.swaplevel().set_names(["station", "var"])
    wide = wide.sort_index(axis=1)
    wide.index = pd.DatetimeIndex(wide.index, name="date")
    return wide


# ==================================================================================================
# validation files (same rules as validation_input() in r/model.R)
# ==================================================================================================

def read_any(path: str | Path) -> pd.DataFrame:
    """Raw weather frame from an .rda (row names = dates) or a .csv (dates in a 'date' column or
    the first column), indexed by date, with the raw column names ("ABQ_Max.TemperatureF", ...)."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        return read_rda(path)
    df = pd.read_csv(path)
    df = df.set_index("date" if "date" in df.columns else df.columns[0])
    df.index = pd.to_datetime(df.index)
    return df


def validation_input(raw: pd.DataFrame, columns: pd.Index) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """What the model may see in a validation file: days 1-15 of each month, cleaned, on a full calendar
    of the years present, aligned to the training `columns` (missing -> NaN -> feature 0).
    Returns (wide, origins), origins = the 15th of every month present in the file."""
    wide = parse_raw(raw)
    years = wide.index.year
    calendar = pd.date_range(f"{years.min()}-01-01", f"{years.max()}-12-31", freq="D", name="date")
    wide = wide.reindex(calendar)
    wide.loc[wide.index.day > config.ORIGIN_DAY] = np.nan      # never use anything after day 15
    wide, _ = clean(wide)
    months = pd.DatetimeIndex(raw.index).to_period("M").unique()
    origins = pd.DatetimeIndex([pd.Timestamp(p.year, p.month, config.ORIGIN_DAY) for p in months], name="origin")
    return wide.reindex(columns=columns), origins
