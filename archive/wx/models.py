"""Features and forecasters. Every forecaster shares one interface:

    model.fit(wide, origins)               # origins = forecast dates t (features use days t-14..t)
    model.predict(wide, origins) -> long   # origin, target_date, station, var, horizon, pred

Sections: features (all-station anomaly design) -> forecasters (baselines, ridge, PCR, selected
regressions, LightGBM for screening only, blends) -> pooled (station-relative features and partial
pooling) -> final_model(), the shipped model mirrored in r/model.R.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from . import config
from .data import Climatology


# ==================================================================================================
# features
#   Feature / target construction for direct multi-horizon forecasting.
#
#   A sample is a forecast *origin* date t. Features may only use days t-HISTORY_DAYS+1 .. t
#   (the validation data only gives us days 1..15 of each month). Targets are the
#   anomalies (value - climatology) of the target vars at t+h for h in HORIZONS.
#
#   Everything is expressed as anomalies, so a missing feature is filled with 0
#   ("assume climatology"), which is a sane default for gappy validation data.
# ==================================================================================================

DEFAULT_SPATIAL_VARS = ["tmax", "tmin", "dpmean", "pmean", "u", "v", "cloud", "hmean", "precip"]


@dataclass
class FeatureSpec:
    spatial_vars: list[str] = field(default_factory=lambda: list(DEFAULT_SPATIAL_VARS))
    spatial_lags: tuple[int, ...] = (0, 1)          # every station, every spatial var
    target_lags: tuple[int, ...] = (0, 1, 2, 3, 6)  # target vars at the target stations
    roll_vars: list[str] = field(default_factory=lambda: ["tmean", "pmean", "dpmean"])
    roll_window: int = config.HISTORY_DAYS          # trailing mean over the full history window
    stations: list[str] | None = None               # None -> all stations present
    seasonal_harmonics: int = 2

    def __post_init__(self):
        max_lag = max([*self.spatial_lags, *self.target_lags, self.roll_window - 1])
        if max_lag >= config.HISTORY_DAYS:
            raise ValueError(f"feature window ({max_lag + 1} days) exceeds the {config.HISTORY_DAYS} "
                             "days available at forecast time")


def _flat(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [f"{s}_{v}_{suffix}" for s, v in df.columns]
    return df


def make_features(anom: pd.DataFrame, origins: pd.DatetimeIndex, spec: FeatureSpec,
                  target_stations=config.TARGET_STATIONS) -> pd.DataFrame:
    origins = pd.DatetimeIndex(origins)
    stations = spec.stations or list(anom.columns.get_level_values("station").unique())
    blocks = []

    sp = anom.loc[:, anom.columns.get_level_values("var").isin(spec.spatial_vars)
                  & anom.columns.get_level_values("station").isin(stations)]
    for lag in spec.spatial_lags:
        blocks.append(_flat(sp.shift(lag).reindex(origins), f"l{lag}"))

    own_lags = [l for l in spec.target_lags if l not in spec.spatial_lags]
    own = anom.loc[:, anom.columns.get_level_values("var").isin(config.TARGETS)
                   & anom.columns.get_level_values("station").isin(target_stations)]
    for lag in own_lags:
        blocks.append(_flat(own.shift(lag).reindex(origins), f"l{lag}"))
    # target-station vars not already covered by spatial vars at the spatial lags
    extra = [v for v in config.TARGETS if v not in spec.spatial_vars]
    if extra:
        ex = own.loc[:, own.columns.get_level_values("var").isin(extra)]
        for lag in spec.spatial_lags:
            blocks.append(_flat(ex.shift(lag).reindex(origins), f"l{lag}"))

    if spec.roll_vars:
        rv = anom.loc[:, anom.columns.get_level_values("var").isin(spec.roll_vars)
                      & anom.columns.get_level_values("station").isin(stations)]
        roll = rv.rolling(spec.roll_window, min_periods=1).mean()
        blocks.append(_flat(roll.reindex(origins), f"r{spec.roll_window}"))

    X = pd.concat(blocks, axis=1)
    if spec.seasonal_harmonics:
        doy = origins.day_of_year.to_numpy() / 365.25
        for k in range(1, spec.seasonal_harmonics + 1):
            X[f"cos{k}"] = np.cos(2 * np.pi * k * doy)
            X[f"sin{k}"] = np.sin(2 * np.pi * k * doy)
    return X.fillna(0.0)


def make_targets(anom: pd.DataFrame, origins: pd.DatetimeIndex,
                 stations=config.TARGET_STATIONS, targets=config.TARGETS,
                 horizons=config.HORIZONS) -> pd.DataFrame:
    """Columns: MultiIndex (station, var, horizon); values: anomaly at origin + horizon."""
    origins = pd.DatetimeIndex(origins)
    sub = anom.loc[:, [(s, v) for s in stations for v in targets]]
    out = {}
    for h in horizons:
        shifted = sub.shift(-h).reindex(origins)
        for (s, v) in sub.columns:
            out[(s, v, h)] = shifted[(s, v)].to_numpy()
    Y = pd.DataFrame(out, index=origins)
    Y.columns = pd.MultiIndex.from_tuples(Y.columns, names=["station", "var", "horizon"])
    return Y


# ==================================================================================================
# models
#   Forecasters. All share one interface so the backtester can treat them uniformly:
#
#       model.fit(wide, origins)              # wide: cleaned frame; origins: training dates t
#       model.predict(wide, origins) -> long  # columns: origin, target_date, station, var, horizon, pred
#
#   `wide` passed to predict only needs data up to each origin (days 1..15 in validation).
#   Every model works in anomaly space around a harmonic climatology fit inside `fit`,
#   so no information from held-out years leaks in through the seasonal cycle.
#
#   Course constraint: final models must be regression / regression variants (OLS, ridge, PCR,
#   basis expansions + interactions). `LGBMForecaster` exists only for exploration / feature
#   identification (see wx.selection), not as a deliverable model.
# ==================================================================================================

def _to_long(pred_wide: pd.DataFrame) -> pd.DataFrame:
    """(origin x (station,var,horizon)) -> long prediction frame."""
    long = pred_wide.stack(["station", "var", "horizon"]).rename("pred").reset_index()
    long = long.rename(columns={long.columns[0]: "origin"})
    long["horizon"] = long["horizon"].astype(int)
    long["target_date"] = long["origin"] + pd.to_timedelta(long["horizon"], unit="D")
    return long[["origin", "target_date", "station", "var", "horizon", "pred"]]


def ridge_path(X: np.ndarray, Y: np.ndarray, alphas, w: np.ndarray | None = None):
    """Ridge for many alphas from ONE SVD (course: 'Ridge regression and the SVD'):
        beta(alpha) = V diag(s / (s^2 + alpha)) U' Yc,  intercept = ybar - xbar' beta.
    Minimizes sum_i w_i (y_i - b0 - x_i'b)^2 + alpha ||b||^2 with w normalized to mean 1, i.e.
    identical to sklearn Ridge(alpha).fit(X, Y, sample_weight=w / w.mean()). Returns [(b0, B), ...]."""
    n = X.shape[0]
    w = np.ones(n) if w is None else np.asarray(w, float) / np.mean(w)
    xm = w @ X / w.sum()
    ym = w @ Y / w.sum()
    sw = np.sqrt(w)[:, None]
    U, sv, Vt = np.linalg.svd((X - xm) * sw, full_matrices=False)
    UtY = U.T @ ((Y - ym) * sw)
    out = []
    for a in alphas:
        B = Vt.T @ ((sv / (sv ** 2 + a))[:, None] * UtY)
        out.append((ym - xm @ B, B))
    return out


def _concat_path(parts: dict) -> pd.DataFrame:
    """{alpha: long preds} -> one long frame with an 'alpha' column."""
    return pd.concat([d.assign(alpha=a) for a, d in parts.items()], ignore_index=True)


class BaseForecaster:
    name = "base"

    def __init__(self, stations=config.TARGET_STATIONS, targets=config.TARGETS,
                 horizons=config.HORIZONS, n_harmonics: int = 3, mean_from_minmax: bool = False):
        self.stations, self.targets, self.horizons = list(stations), list(targets), list(horizons)
        self.n_harmonics = n_harmonics
        self.mean_from_minmax = mean_from_minmax

    # -- helpers -----------------------------------------------------------
    def _fit_clim(self, wide):
        self.clim_ = Climatology(self.n_harmonics).fit(wide)
        return self.clim_.anomalies(wide)

    def _out_cols(self):
        return pd.MultiIndex.from_tuples(
            [(s, v, h) for s in self.stations for v in self.targets for h in self.horizons],
            names=["station", "var", "horizon"])

    def _add_clim(self, anom_pred: pd.DataFrame) -> pd.DataFrame:
        """anomaly predictions (origin x (s,v,h)) -> absolute predictions."""
        out = anom_pred.copy()
        for h in self.horizons:
            clim = self.clim_.predict(anom_pred.index + pd.Timedelta(days=h))
            for s in self.stations:
                for v in self.targets:
                    out[(s, v, h)] = anom_pred[(s, v, h)].to_numpy() + clim[(s, v)].to_numpy()
        return out

    def _finish(self, pred_wide: pd.DataFrame) -> pd.DataFrame:
        if self.mean_from_minmax and "tmean" in self.targets:
            for s in self.stations:
                for h in self.horizons:
                    pred_wide[(s, "tmean", h)] = (pred_wide[(s, "tmax", h)] + pred_wide[(s, "tmin", h)]) / 2
        return _to_long(pred_wide)

    def fit(self, wide, origins):
        raise NotImplementedError

    def predict(self, wide, origins):
        raise NotImplementedError


class ClimatologyForecaster(BaseForecaster):
    """Predict the smooth seasonal mean for the target date."""
    name = "climatology"

    def fit(self, wide, origins=None):
        self._fit_clim(wide)
        return self

    def predict(self, wide, origins):
        zeros = pd.DataFrame(0.0, index=pd.DatetimeIndex(origins), columns=self._out_cols())
        return self._finish(self._add_clim(zeros))


class PersistenceForecaster(BaseForecaster):
    """Tomorrow (and every later day) = today."""
    name = "persistence"

    def fit(self, wide, origins=None):
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        today = wide.reindex(origins)
        pred = pd.DataFrame({(s, v, h): today[(s, v)].to_numpy()
                             for s in self.stations for v in self.targets for h in self.horizons},
                            index=origins)
        pred.columns = self._out_cols()
        return self._finish(pred)


class DampedAnomalyForecaster(BaseForecaster):
    """clim(t+h) + phi_{s,v,h} * anomaly(t):  an AR(1)-flavoured blend of persistence and
    climatology, with phi fit by least squares (no intercept) per output."""
    name = "damped_anomaly"

    def fit(self, wide, origins):
        anom = self._fit_clim(wide)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        x = anom.reindex(pd.DatetimeIndex(origins))
        self.phi_ = {}
        for (s, v, h) in Y.columns:
            xi, yi = x[(s, v)].to_numpy(), Y[(s, v, h)].to_numpy()
            m = ~(np.isnan(xi) | np.isnan(yi))
            self.phi_[(s, v, h)] = float(xi[m] @ yi[m] / (xi[m] @ xi[m]))
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        x = self.clim_.anomalies(wide).reindex(origins).fillna(0.0)
        pred = pd.DataFrame({c: self.phi_[c] * x[c[:2]].to_numpy() for c in self._out_cols()},
                            index=origins)
        pred.columns = self._out_cols()
        return self._finish(self._add_clim(pred))


class RidgeForecaster(BaseForecaster):
    """Multi-output ridge regression of target anomalies on a big spatial anomaly feature set
    (all stations x several vars x a couple of lags). One alpha shared across outputs.
    R equivalent: glmnet(alpha = 0) with standardize = TRUE."""
    name = "ridge"

    def __init__(self, alpha: float | dict = 3000.0, spec: FeatureSpec | None = None,
                 season_interact: int = 0, hinge: bool = False, clip_q: float | None = None,
                 weight: str | None = None, **kw):
        """alpha: one value for all outputs, or {horizon: alpha} (longer horizons have less
        signal and want more shrinkage).
        season_interact: K > 0 adds X*cos(2 pi k doy), X*sin(2 pi k doy) for k <= K, i.e. every
        coefficient becomes a smooth function of the time of year (a varying-coefficient /
        functional linear model with a sinusoid basis -- still linear in the parameters).
        hinge: add max(x, 0) for every non-seasonal feature -> piecewise-linear effect with a knot at
        0 (separate slopes for above- and below-normal anomalies).
        clip_q: winsorize every feature at its training [q, 1-q] quantiles (saturating effects).
        weight: 'month' -> weighted least squares with w = 1 / sigma^2(target month), sigma^2 the
        mean training anomaly variance of the target outputs in that calendar month."""
        super().__init__(**kw)
        self.alpha = alpha
        self.spec = spec or FeatureSpec()
        self.season_interact = season_interact
        self.hinge, self.clip_q, self.weight = hinge, clip_q, weight

    def _design(self, anom, origins) -> pd.DataFrame:
        X = make_features(anom, origins, self.spec, self.stations)
        if self.season_interact:
            base = X[[c for c in X.columns if not c.startswith(("cos", "sin"))]]
            doy = pd.DatetimeIndex(origins).day_of_year.to_numpy() / 365.25
            parts = [X]
            for k in range(1, self.season_interact + 1):
                for tag, fn in (("c", np.cos), ("s", np.sin)):
                    w = fn(2 * np.pi * k * doy)[:, None]
                    parts.append(pd.DataFrame(base.to_numpy() * w, index=X.index,
                                              columns=[f"{c}*{tag}{k}" for c in base.columns]))
            X = pd.concat(parts, axis=1)
        if self.hinge:
            base = X[[c for c in X.columns if not c.startswith(("cos", "sin"))]]
            X = pd.concat([X, pd.DataFrame(np.maximum(base.to_numpy(), 0.0), index=X.index,
                                           columns=[f"{c}+" for c in base.columns])], axis=1)
        if self.clip_q is not None:
            if not hasattr(self, "lo_"):
                self.lo_ = X.quantile(self.clip_q)
                self.hi_ = X.quantile(1 - self.clip_q)
            X = X.clip(self.lo_[X.columns], self.hi_[X.columns], axis=1)
        return X

    def _alpha(self, h):
        return self.alpha[h] if isinstance(self.alpha, dict) else self.alpha

    def fit(self, wide, origins):
        for attr in ("lo_", "hi_"):
            if hasattr(self, attr):
                delattr(self, attr)
        anom = self._fit_clim(wide)
        X = self._design(anom, origins)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        ok = Y.notna().all(axis=1).to_numpy()
        self.feature_names_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X[ok])
        Xs = self.scaler_.transform(X[ok])
        self.out_cols_ = Y.columns
        self.models_ = {}
        for h in self.horizons:
            cols = [c for c in Y.columns if c[2] == h]
            w = None
            if self.weight == "month":
                Yh = Y.loc[ok, cols]
                month = (Yh.index + pd.Timedelta(days=h)).month
                var_m = (Yh ** 2).mean(axis=1).groupby(month).mean()
                w = 1.0 / var_m.reindex(month).to_numpy()
                w = w / w.mean()
            self.models_[h] = (cols, Ridge(alpha=self._alpha(h)).fit(Xs, Y.loc[ok, cols].to_numpy(),
                                                                     sample_weight=w))
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        anom = self.clim_.anomalies(wide)
        Xs = self.scaler_.transform(self._design(anom, origins)[self.feature_names_])
        parts = [pd.DataFrame(m.predict(Xs), index=origins, columns=pd.MultiIndex.from_tuples(cols))
                 for cols, m in self.models_.values()]
        P = pd.concat(parts, axis=1)
        P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
        P = P[self.out_cols_]
        return self._finish(self._add_clim(P))

    def coef_frame(self) -> pd.DataFrame:
        """Standardized coefficients: rows = features, cols = (station, var, horizon)."""
        C = pd.concat([pd.DataFrame(m.coef_.T, index=self.feature_names_,
                                    columns=pd.MultiIndex.from_tuples(cols))
                       for cols, m in self.models_.values()], axis=1)
        C.columns = C.columns.set_names(["station", "var", "horizon"])
        return C


class RidgePathForecaster(RidgeForecaster):
    """RidgeForecaster for a whole list of alphas at once (one SVD per horizon). predict() returns
    the long frame with an extra 'alpha' column. Supports hinge / clip_q / weight like the parent.
    Choose alpha per horizon from a backtest, then refit RidgeForecaster(alpha={h: a})."""
    name = "ridge_path"

    def __init__(self, alphas=(1000, 3000, 10000), **kw):
        super().__init__(alpha=None, **kw)
        self.alphas = list(alphas)

    def fit(self, wide, origins):
        for attr in ("lo_", "hi_"):
            if hasattr(self, attr):
                delattr(self, attr)
        anom = self._fit_clim(wide)
        X = self._design(anom, origins)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        ok = Y.notna().all(axis=1).to_numpy()
        self.feature_names_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X[ok])
        Xs = self.scaler_.transform(X[ok])
        self.out_cols_ = Y.columns
        self.paths_ = {}
        for h in self.horizons:
            cols = [c for c in Y.columns if c[2] == h]
            Yh = Y.loc[ok, cols]
            w = None
            if self.weight == "month":
                month = (Yh.index + pd.Timedelta(days=h)).month
                var_m = (Yh ** 2).mean(axis=1).groupby(month).mean()
                w = 1.0 / var_m.reindex(month).to_numpy()
            self.paths_[h] = (cols, ridge_path(Xs, Yh.to_numpy(), self.alphas, w))
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        Xs = self.scaler_.transform(self._design(self.clim_.anomalies(wide), origins)[self.feature_names_])
        out = {}
        for i, a in enumerate(self.alphas):
            parts = []
            for h, (cols, path) in self.paths_.items():
                b0, B = path[i]
                parts.append(pd.DataFrame(Xs @ B + b0, index=origins, columns=pd.MultiIndex.from_tuples(cols)))
            P = pd.concat(parts, axis=1)
            P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
            out[a] = self._finish(self._add_clim(P[self.out_cols_]))
        return _concat_path(out)


def ridge_edf(Xs: np.ndarray, alpha: float) -> float:
    """Effective degrees of freedom tr[X (X'X + alpha I)^-1 X'] = sum s_j^2 / (s_j^2 + alpha)
    (course notes, 'Ridge regression effective degrees of freedom'); Xs = standardized design."""
    sv = np.linalg.svd(Xs - Xs.mean(axis=0), compute_uv=False)
    return float(np.sum(sv ** 2 / (sv ** 2 + alpha)))


class PCRForecaster(BaseForecaster):
    """Principal components regression: standardize the anomaly features, project onto the top-k
    right singular vectors (EOFs of the national anomaly field), then OLS of each target on those
    k scores. The hard-threshold cousin of ridge: ridge shrinks component j by s_j^2/(s_j^2+alpha),
    PCR keeps the first k untouched and drops the rest.  n_components: int or {horizon: int}."""
    name = "pcr"

    def __init__(self, n_components: int | dict = 50, spec: FeatureSpec | None = None, **kw):
        super().__init__(**kw)
        self.n_components = n_components
        self.spec = spec or FeatureSpec()

    def _k(self, h):
        return self.n_components[h] if isinstance(self.n_components, dict) else self.n_components

    def fit(self, wide, origins):
        anom = self._fit_clim(wide)
        X = make_features(anom, origins, self.spec, self.stations)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        ok = Y.notna().all(axis=1).to_numpy()
        self.feature_names_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X[ok])
        Xs = self.scaler_.transform(X[ok])
        kmax = max(self._k(h) for h in self.horizons)
        _, self.sv_, Vt = np.linalg.svd(Xs, full_matrices=False)
        self.V_ = Vt[:kmax].T                       # p x kmax loadings (EOFs)
        Z = Xs @ self.V_
        self.out_cols_ = Y.columns
        self.models_ = {}
        for h in self.horizons:
            cols = [c for c in Y.columns if c[2] == h]
            k = self._k(h)
            self.models_[h] = (cols, k, LinearRegression().fit(Z[:, :k], Y.loc[ok, cols].to_numpy()))
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        X = make_features(self.clim_.anomalies(wide), origins, self.spec, self.stations)
        Z = self.scaler_.transform(X[self.feature_names_]) @ self.V_
        parts = [pd.DataFrame(m.predict(Z[:, :k]), index=origins, columns=pd.MultiIndex.from_tuples(cols))
                 for cols, k, m in self.models_.values()]
        P = pd.concat(parts, axis=1)
        P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
        return self._finish(self._add_clim(P[self.out_cols_]))


class SelectedRegressionForecaster(BaseForecaster):
    """A separate small regression per output (station, var, horizon) on a hand-picked or
    LightGBM-identified feature subset: OLS when alpha == 0, ridge otherwise.
    selected: {(station, var, horizon): [feature names]} (see wx.selection.top_k)."""
    name = "selected_ols"

    def __init__(self, selected: dict, alpha: float | list = 0.0, spec: FeatureSpec | None = None, **kw):
        """alpha: 0 -> OLS; a float -> ridge; a list -> whole ridge path (predict adds 'alpha' column)."""
        super().__init__(**kw)
        self.selected = selected
        self.alpha = alpha
        self.spec = spec or FeatureSpec()

    def fit(self, wide, origins):
        anom = self._fit_clim(wide)
        X = make_features(anom, origins, self.spec, self.stations)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        self.out_cols_ = Y.columns
        self.models_ = {}
        path = isinstance(self.alpha, (list, tuple))
        for c in Y.columns:
            feats = self.selected[c]
            y = Y[c].to_numpy()
            m = ~np.isnan(y)
            sc = StandardScaler().fit(X.loc[m, feats])
            Xs = sc.transform(X.loc[m, feats])
            if path:
                self.models_[c] = (feats, sc, ridge_path(Xs, y[m][:, None], self.alpha))
            else:
                reg = LinearRegression() if self.alpha == 0 else Ridge(alpha=self.alpha)
                self.models_[c] = (feats, sc, reg.fit(Xs, y[m]))
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        X = make_features(self.clim_.anomalies(wide), origins, self.spec, self.stations)
        if not isinstance(self.alpha, (list, tuple)):
            P = pd.DataFrame({c: reg.predict(sc.transform(X[feats]))
                              for c, (feats, sc, reg) in self.models_.items()}, index=origins)
            P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
            return self._finish(self._add_clim(P[self.out_cols_]))
        Z = {c: sc.transform(X[feats]) for c, (feats, sc, _) in self.models_.items()}
        out = {}
        for i, a in enumerate(self.alpha):
            P = pd.DataFrame({c: (Z[c] @ path[i][1] + path[i][0]).ravel()
                              for c, (_, _, path) in self.models_.items()}, index=origins)
            P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
            out[a] = self._finish(self._add_clim(P[self.out_cols_]))
        return _concat_path(out)


class LGBMForecaster(RidgeForecaster):
    """EXPLORATION ONLY (not an allowed final model): one LightGBM regressor per output.
    Slow-ish (225 models per fit) -- restrict `stations`/`targets`/`horizons` for experiments."""
    name = "lgbm"

    def __init__(self, params: dict | None = None, spec: FeatureSpec | None = None, **kw):
        super().__init__(alpha=0.0, spec=spec, **kw)
        self.params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5.0,
                           verbose=-1, n_jobs=-1)
        self.params.update(params or {})

    def fit(self, wide, origins):
        import lightgbm as lgb
        anom = self._fit_clim(wide)
        X = make_features(anom, origins, self.spec, self.stations)
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        self.feature_names_ = list(X.columns)
        self.out_cols_ = Y.columns
        self.models_ = {}
        Xn = X.to_numpy(dtype=np.float32)
        for c in Y.columns:
            y = Y[c].to_numpy()
            m = ~np.isnan(y)
            self.models_[c] = lgb.LGBMRegressor(**self.params).fit(Xn[m], y[m])
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        anom = self.clim_.anomalies(wide)
        X = make_features(anom, origins, self.spec, self.stations)[self.feature_names_]
        Xn = X.to_numpy(dtype=np.float32)
        P = pd.DataFrame({c: self.models_[c].predict(Xn) for c in self.out_cols_}, index=origins)
        P.columns = self.out_cols_
        return self._finish(self._add_clim(P))


class BlendForecaster(BaseForecaster):
    """Weighted average of several forecasters' predictions. With linear components this is
    itself a linear predictor (coefficients = weighted average of the components' coefficients)."""
    name = "blend"

    def __init__(self, components: dict, weights: dict | None = None):
        super().__init__()
        self.components = components
        self.weights = weights or {k: 1 / len(components) for k in components}

    def fit(self, wide, origins):
        for m in self.components.values():
            m.fit(wide, origins)
        return self

    def predict(self, wide, origins):
        key = ["origin", "target_date", "station", "var", "horizon"]
        out = None
        for k, m in self.components.items():
            p = m.predict(wide, origins).set_index(key)["pred"] * self.weights[k]
            out = p if out is None else out + p
        return out.rename("pred").reset_index()


# ==================================================================================================
# pooled
#   Per-airport vs global modelling with station-RELATIVE features.
#
#   The all-station ridge in wx.models has *per-airport coefficients on absolute features* ("DEN_pmean_l0").
#   Those coefficients can't be shared across airports, because "DEN pressure" means something different
#   for BOS than for SLC. To pool across airports we re-express the field relative to each target:
#
#       own_<var>_l<lag>         the target airport's own anomalies
#       <Q><r>_<var>_l<lag>      mean anomaly over stations in quadrant Q in {N, E, S, W} (bearing from the
#                                target) and distance ring r in {1: 0-500 km, 2: 500-1200 km, 3: 1200-2500 km}
#       ..._r15                  15-day trailing means of tmean / pmean / dpmean (own and per region)
#
#   With identical feature *meanings* at every airport we can fit:
#
#       mode="local"    a separate ridge per airport                      (no pooling)
#       mode="pooled"   one ridge shared by all 15 airports               (complete pooling)
#       mode="partial"  beta_s = beta_pooled + ridge(y_s - X_s beta_pooled ; alpha_dev)
#                       each airport is shrunk toward the shared model (partial pooling, like a
#                       random-coefficients model: alpha_dev -> inf gives "pooled", and
#                       beta_pooled = 0 gives "local").
#
#   `alpha` (local/pooled) or `alpha_dev` (partial) may be a list -> the whole ridge path is returned
#   with an 'alpha' column (one SVD per fit, see wx.models.ridge_path).
# ==================================================================================================

RINGS = [(0, 500), (500, 1200), (1200, 2500)]
QUADRANTS = {"N": (315, 45), "E": (45, 135), "S": (135, 225), "W": (225, 315)}
ROLL_VARS = ("tmean", "pmean", "dpmean")


def _haversine_bearing(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return dist, (np.degrees(np.arctan2(y, x)) + 360) % 360


def regions_for(target: str, stations) -> dict[str, list[str]]:
    """{'W2': [stations west of target, 500-1200 km away], ...}."""
    lat0, lon0 = config.STATION_COORDS[target]
    out = {f"{q}{i + 1}": [] for q in QUADRANTS for i in range(len(RINGS))}
    for s in stations:
        if s == target:
            continue
        d, b = _haversine_bearing(lat0, lon0, *config.STATION_COORDS[s])
        for i, (lo, hi) in enumerate(RINGS):
            if lo <= d < hi:
                for q, (a, c) in QUADRANTS.items():
                    if ((b >= a or b < c) if a > c else (a <= b < c)):
                        out[f"{q}{i + 1}"].append(s)
    return out


def nearest(target: str, k: int, stations=None) -> list[str]:
    stations = stations or config.ALL_STATIONS
    lat0, lon0 = config.STATION_COORDS[target]
    d = {s: _haversine_bearing(lat0, lon0, *config.STATION_COORDS[s])[0] for s in stations if s != target}
    return sorted(d, key=d.get)[:k]


class RelativeFeatureBuilder:
    """Vectorized builder: computes, once per anomaly frame, every (target, region, var, lag) mean."""

    def __init__(self, anom: pd.DataFrame, spatial_vars=None, lags=(0, 1), window=config.HISTORY_DAYS):
        self.spatial_vars = list(spatial_vars or DEFAULT_SPATIAL_VARS)
        self.own_vars = list(dict.fromkeys(self.spatial_vars + ["tmean"]))
        self.lags, self.window = lags, window
        self.stations = list(anom.columns.get_level_values("station").unique())
        self.index = anom.index
        allv = list(dict.fromkeys(self.own_vars + list(ROLL_VARS)))
        self.M = {v: anom.xs(v, axis=1, level="var")[self.stations].to_numpy() for v in allv}
        self.R = {v: pd.DataFrame(self.M[v]).rolling(window, min_periods=1).mean().to_numpy() for v in ROLL_VARS}

    @staticmethod
    def _shift(a, lag):
        if lag == 0:
            return a
        out = np.full_like(a, np.nan)
        out[lag:] = a[:-lag]
        return out

    def build(self, target: str, origins) -> pd.DataFrame:
        origins = pd.DatetimeIndex(origins)
        rows = self.index.get_indexer(origins)
        idx = {s: i for i, s in enumerate(self.stations)}
        regs = {r: [idx[m] for m in mem] for r, mem in regions_for(target, self.stations).items()}
        t = idx[target]
        cols = {}

        def region_mean(a, members):
            if not members:
                return np.zeros(len(rows))
            with np.errstate(all="ignore"):
                return np.nanmean(a[rows][:, members], axis=1)

        for lag in self.lags:
            for v in self.own_vars:
                cols[f"own_{v}_l{lag}"] = self._shift(self.M[v], lag)[rows, t]
            for r, mem in regs.items():
                for v in self.spatial_vars:
                    cols[f"{r}_{v}_l{lag}"] = region_mean(self._shift(self.M[v], lag), mem)
        for v in ROLL_VARS:
            cols[f"own_{v}_r{self.window}"] = self.R[v][rows, t]
            for r, mem in regs.items():
                cols[f"{r}_{v}_r{self.window}"] = region_mean(self.R[v], mem)
        doy = origins.day_of_year.to_numpy() / 365.25
        for k in (1, 2):
            cols[f"cos{k}"] = np.cos(2 * np.pi * k * doy)
            cols[f"sin{k}"] = np.sin(2 * np.pi * k * doy)
        return pd.DataFrame(cols, index=origins).fillna(0.0)


class PooledRidgeForecaster(BaseForecaster):
    """Ridge on station-relative features with local / pooled / partial pooling (see module doc)."""
    name = "pooled_ridge"

    def __init__(self, mode: str = "pooled", alpha=1000.0, alpha_dev=1000.0, **kw):
        super().__init__(**kw)
        assert mode in ("local", "pooled", "partial")
        self.mode, self.alpha, self.alpha_dev = mode, alpha, alpha_dev

    @staticmethod
    def _a(a, h):
        return a[h] if isinstance(a, dict) else a

    def _path_values(self):
        v = self.alpha_dev if self.mode == "partial" else self.alpha
        return list(v) if isinstance(v, (list, tuple)) else None

    def fit(self, wide, origins):
        anom = self._fit_clim(wide)
        fb = RelativeFeatureBuilder(anom)
        F = {s: fb.build(s, origins) for s in self.stations}
        Y = make_targets(anom, origins, self.stations, self.targets, self.horizons)
        self.feature_names_ = list(next(iter(F.values())).columns)
        allX = np.vstack([F[s].to_numpy() for s in self.stations])
        self.mu_, self.sd_ = allX.mean(0), allX.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = {s: (F[s].to_numpy() - self.mu_) / self.sd_ for s in self.stations}
        grid = self._path_values()
        self.coef_ = {}   # (s, h) -> [(b0, B) per grid value]
        for h in self.horizons:
            ys = {s: Y.loc[:, [(s, v, h) for v in self.targets]].to_numpy() for s in self.stations}
            ok = {s: ~np.isnan(ys[s]).any(axis=1) for s in self.stations}
            if self.mode in ("pooled", "partial"):
                Xp = np.vstack([Z[s][ok[s]] for s in self.stations])
                Yp = np.vstack([ys[s][ok[s]] for s in self.stations])
                if self.mode == "pooled":
                    base_path = ridge_path(Xp, Yp, grid or [self._a(self.alpha, h)])
                else:
                    base = ridge_path(Xp, Yp, [self._a(self.alpha, h)])[0]
            for s in self.stations:
                X, y = Z[s][ok[s]], ys[s][ok[s]]
                if self.mode == "local":
                    self.coef_[(s, h)] = ridge_path(X, y, grid or [self._a(self.alpha, h)])
                elif self.mode == "pooled":
                    self.coef_[(s, h)] = base_path
                else:
                    b0, B = base
                    resid = y - (X @ B + b0)
                    dev = ridge_path(X, resid, grid or [self._a(self.alpha_dev, h)])
                    self.coef_[(s, h)] = [(b0 + d0, B + dB) for d0, dB in dev]
        return self

    def predict(self, wide, origins):
        origins = pd.DatetimeIndex(origins)
        fb = RelativeFeatureBuilder(self.clim_.anomalies(wide))
        Z = {s: (fb.build(s, origins)[self.feature_names_].to_numpy() - self.mu_) / self.sd_
             for s in self.stations}
        grid = self._path_values()
        out = {}
        for i, g in enumerate(grid or [None]):
            cols = {}
            for s in self.stations:
                for h in self.horizons:
                    b0, B = self.coef_[(s, h)][i]
                    P = Z[s] @ B + b0
                    for j, v in enumerate(self.targets):
                        cols[(s, v, h)] = P[:, j]
            P = pd.DataFrame(cols, index=origins)
            P.columns = pd.MultiIndex.from_tuples(list(P.columns), names=["station", "var", "horizon"])
            out[g] = self._finish(self._add_clim(P[self._out_cols()]))
        return _concat_path(out) if grid else out[None]


# ==================================================================================================
# final model
# ==================================================================================================

def final_model() -> BlendForecaster:
    """The shipped model (mirrored in r/model.R): 50/50 average of
    (a) per-airport ridge on the all-station anomaly field (lags 0-1), alpha per horizon, and
    (b) partially pooled ridge on station-relative features."""
    ridge = RidgeForecaster(alpha={1: 3000, 2: 3000, 3: 10000, 4: 10000, 5: 30000},
                            spec=FeatureSpec(target_lags=(0, 1)))
    pooled = PooledRidgeForecaster("partial", alpha=1000,
                                   alpha_dev={1: 300, 2: 1000, 3: 3000, 4: 10000, 5: 30000})
    return BlendForecaster({"ridge": ridge, "pooled": pooled}, {"ridge": 0.5, "pooled": 0.5})
