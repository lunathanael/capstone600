import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

from config import FIELD_VARS, HISTORY_DAYS, HORIZONS, ROLL_VARS, TARGET_STATIONS, TARGETS
from data import dates_of
from seasonality import harmonics


def days_before(m, rows, days):
    return m.shift(days).iloc[rows]


def days_after(m, rows, days):
    return m.shift(-days).iloc[rows]


def trailing_mean(m):
    return m.rolling(HISTORY_DAYS, min_periods=1).mean()


def season_terms(dates):
    return pd.DataFrame(harmonics(dates, 2), index=dates, columns=["cos1", "sin1", "cos2", "sin2"])


def targets(anom, rows, horizon, stations=TARGET_STATIONS):
    return pd.concat([days_after(anom[var][stations], rows, horizon).add_suffix(f"_{var}") for var in TARGETS],
                     axis=1)


def complete(Y):
    return ~np.isnan(np.asarray(Y)).any(axis=1)


def training_rows(dates, exclude_year=None):
    ok = ((dates >= dates.min() + pd.Timedelta(days=HISTORY_DAYS - 1))
          & (dates <= dates.max() - pd.Timedelta(days=max(HORIZONS))))
    if exclude_year is not None:
        start = pd.Timestamp(f"{exclude_year}-01-01") - pd.Timedelta(days=max(HORIZONS))
        end = pd.Timestamp(f"{exclude_year}-12-31") + pd.Timedelta(days=HISTORY_DAYS - 1)
        ok &= ~((dates >= start) & (dates <= end))
    return np.flatnonzero(ok)


def national_features(anom, rows):
    stations = list(anom["tmax"].columns)

    def lagged(variables, at, lag):
        return [days_before(anom[var][at], rows, lag).add_suffix(f"_{var}_l{lag}") for var in variables]

    averages = [trailing_mean(anom[var]).iloc[rows].add_suffix(f"_{var}_r{HISTORY_DAYS}") for var in ROLL_VARS]
    X = pd.concat(lagged(FIELD_VARS, stations, 0) + lagged(FIELD_VARS, stations, 1)
                  + lagged(["tmean"], TARGET_STATIONS, 0) + lagged(["tmean"], TARGET_STATIONS, 1)
                  + averages + [season_terms(dates_of(anom)[rows])], axis=1)
    return X.fillna(0)


REGIONS = [quadrant + ring for ring in "123" for quadrant in "NESW"]
RING_EDGES_KM = [0, 500, 1200, 2500]
EARTH_RADIUS_KM = 6371


def regions_around(target, coords):
    t = coords.loc[coords.station == target].iloc[0]
    o = coords.loc[coords.station != target]
    t_lat, t_lon, lat, lon = np.radians(t.lat), np.radians(t.lon), np.radians(o.lat), np.radians(o.lon)
    km = pd.Series(EARTH_RADIUS_KM * haversine_distances([[t_lat, t_lon]], np.column_stack([lat, lon]))[0],
                   index=o.index)
    # compass bearing from the target to each station
    bearing = np.degrees(np.arctan2(np.sin(lon - t_lon) * np.cos(lat),
                                    np.cos(t_lat) * np.sin(lat) - np.sin(t_lat) * np.cos(lat) * np.cos(lon - t_lon))) % 360
    ring = pd.cut(km, RING_EDGES_KM, labels=["1", "2", "3"], right=False)
    quadrant = np.select([(bearing >= 315) | (bearing < 45), bearing < 135, bearing < 225], ["N", "E", "S"], "W")
    region = quadrant + ring.astype(str)
    return {r: list(o.station[region == r]) for r in REGIONS}


def relative_features(anom, rows, target, regions):
    def region_means(m):
        return {r: m[members].mean(axis=1) if members else pd.Series(0.0, index=m.index)
                for r, members in regions.items()}

    cols = {}
    for lag in (0, 1):
        for var in FIELD_VARS + ["tmean"]:
            cols[f"own_{var}_l{lag}"] = days_before(anom[var][target], rows, lag)
        for var in FIELD_VARS:
            for r, mean in region_means(days_before(anom[var], rows, lag)).items():
                cols[f"{r}_{var}_l{lag}"] = mean
    for var in ROLL_VARS:
        avg = trailing_mean(anom[var]).iloc[rows]
        cols[f"own_{var}_r{HISTORY_DAYS}"] = avg[target]
        for r, mean in region_means(avg).items():
            cols[f"{r}_{var}_r{HISTORY_DAYS}"] = mean
    X = pd.concat([pd.DataFrame(cols), season_terms(dates_of(anom)[rows])], axis=1)
    return X.fillna(0)
