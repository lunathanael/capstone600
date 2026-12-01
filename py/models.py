import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as F
from config import HORIZONS, STATIONS_CSV, TARGET_STATIONS, TARGETS, Params
from data import dates_of
from seasonality import Seasonality


class NationalRidge:
    """Per-airport ridge on all 98 stations"""

    def __init__(self, alphas):
        self.alphas = alphas

    def fit(self, anom, rows):
        X = F.national_features(anom, rows).to_numpy()
        Y = [F.targets(anom, rows, h) for h in HORIZONS]
        ok = np.logical_and.reduce([F.complete(y) for y in Y])
        self.columns = list(Y[0].columns)
        self.models = [make_pipeline(StandardScaler(), Ridge(alpha)).fit(X[ok], y.to_numpy()[ok])
                       for alpha, y in zip(self.alphas, Y)]
        return self

    def predict(self, anom, rows):
        X = F.national_features(anom, rows).to_numpy()
        return [pd.DataFrame(model.predict(X), columns=self.columns) for model in self.models]


class PooledRidge:
    """Partially pooled ridge: each airport's coefficients are shrunk toward one shared ridge"""

    def __init__(self, shared_alpha, deviation_alphas):
        self.shared_alpha = shared_alpha
        self.deviation_alphas = deviation_alphas

    def fit(self, anom, rows, coords):
        self.regions = {s: F.regions_around(s, coords) for s in TARGET_STATIONS}
        X = {s: F.relative_features(anom, rows, s, self.regions[s]).to_numpy() for s in TARGET_STATIONS}
        self.scaler = StandardScaler().fit(np.vstack(list(X.values())))
        Z = {s: self.scaler.transform(x) for s, x in X.items()}

        self.shared, self.deviations = [], []
        for h, dev_alpha in zip(HORIZONS, self.deviation_alphas):
            complete_rows = {}
            for s in TARGET_STATIONS:
                y = F.targets(anom, rows, h, [s]).to_numpy()
                ok = F.complete(y)
                complete_rows[s] = (Z[s][ok], y[ok])
            shared = Ridge(self.shared_alpha).fit(np.vstack([z for z, _ in complete_rows.values()]),
                                                  np.vstack([y for _, y in complete_rows.values()]))
            self.shared.append(shared)
            self.deviations.append({s: Ridge(dev_alpha).fit(z, y - shared.predict(z))
                                    for s, (z, y) in complete_rows.items()})
        return self

    def predict(self, anom, rows):
        Z = {s: self.scaler.transform(F.relative_features(anom, rows, s, regions).to_numpy())
             for s, regions in self.regions.items()}
        return [pd.concat([pd.DataFrame(shared.predict(Zs) + deviations[s].predict(Zs),
                                        columns=[f"{s}_{v}" for v in TARGETS])
                           for s, Zs in Z.items()], axis=1)
                for shared, deviations in zip(self.shared, self.deviations)]


class Forecaster:
    def __init__(self, params=Params()):
        self.params = params

    def fit(self, wx, rows=None, coords=None):
        p = self.params
        rows = F.training_rows(dates_of(wx)) if rows is None else rows
        coords = pd.read_csv(STATIONS_CSV) if coords is None else coords
        self.seasonality = Seasonality(p.harmonics).fit(wx)
        anom = self.seasonality.anomalies(wx)
        self.national = NationalRidge(p.national_alphas).fit(anom, rows)
        self.pooled = PooledRidge(p.pooled_alpha, p.pooled_dev_alphas).fit(anom, rows, coords)
        return self

    def predict(self, wx, origins):
        wx = self._match_training_columns(wx)
        anom = self.seasonality.anomalies(wx)
        origins = pd.DatetimeIndex(origins)
        rows = dates_of(wx).get_indexer(origins)
        if (rows < 0).any():
            raise ValueError("origin dates are not inside the supplied data")

        w = self.params.blend
        out = []
        for h, national, pooled in zip(HORIZONS, self.national.predict(anom, rows), self.pooled.predict(anom, rows)):
            anomaly = w * national + (1 - w) * pooled[national.columns]
            target_dates = origins + pd.Timedelta(days=h)
            normal = pd.concat([self.seasonality.normal(target_dates, v)[TARGET_STATIONS].add_suffix(f"_{v}")
                                for v in TARGETS], axis=1)
            pred = (anomaly + normal[anomaly.columns].to_numpy()).assign(origin=origins, target_date=target_dates,
                                                                         horizon=h)
            long = pred.melt(id_vars=["origin", "target_date", "horizon"], var_name="key", value_name="pred")
            long[["station", "var"]] = long.key.str.split("_", expand=True)
            out.append(long[["origin", "target_date", "station", "var", "horizon", "pred"]])
        return pd.concat(out, ignore_index=True)

    def _match_training_columns(self, wx):
        empty = pd.DataFrame(index=dates_of(wx), dtype=float)
        return {v: wx.get(v, empty).reindex(columns=self.seasonality.stations(v)).astype(float)
                for v in self.seasonality.variables}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
