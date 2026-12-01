import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from data import dates_of


def harmonics(dates, k):
    angle = 2 * np.pi * (pd.DatetimeIndex(dates) - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.2425
    return np.column_stack([f(i * angle) for i in range(1, k + 1) for f in (np.cos, np.sin)])


class Seasonality:
    def __init__(self, k=3):
        self.k = k

    def fit(self, wx):
        has_data = np.logical_or.reduce([m.notna().any(axis=1).to_numpy() for m in wx.values()])
        X = harmonics(dates_of(wx)[has_data], self.k)

        def fit_one(y):
            ok = ~np.isnan(y)
            if ok.sum() <= 5 * (X.shape[1] + 1):
                return None
            return LinearRegression().fit(X[ok], y[ok])

        self.models = {var: {s: fit_one(m[s].to_numpy()[has_data]) for s in m.columns} for var, m in wx.items()}
        return self

    @property
    def variables(self):
        return list(self.models)

    def stations(self, var):
        return list(self.models[var])

    def normal(self, dates, var):
        X = harmonics(dates, self.k)
        return pd.DataFrame({s: model.predict(X) if model else np.nan for s, model in self.models[var].items()},
                            index=pd.DatetimeIndex(dates))

    def anomalies(self, wx):
        dates = dates_of(wx)
        return {var: wx[var] - self.normal(dates, var)[wx[var].columns] for var in wx}
