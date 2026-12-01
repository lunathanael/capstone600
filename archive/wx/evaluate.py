"""Evaluation: protocol-faithful backtests, tuning helpers, the experiment registry, and the
post-hoc analyses (Bayes-floor surrogate, regression diagnostics, extra feature trials).

    backtest()/cached_backtest()   leave-one-year-out, emulating "see days 1-15, predict 16-20"
    tuned()/mse_table()            tune on folds 2005-09, report on folds 2010-14
    run_experiments(group)         every cached backtest the notebook reads (python -m wx research)
    linear_floor(), diagnostics(), feature_trials()   cached tables for the notebook (python -m wx analysis)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from . import config
from .data import Climatology
from .models import FeatureSpec, make_features, make_targets


# ==================================================================================================
# evaluate
#   Backtesting that mimics the validation protocol.
#
#   Protocol: for each month of an unseen year, we get days 1..15 and predict days 16..20
#   (horizons 1..5 from origin = day 15). Score = MSE over 3 vars x 15 stations x 12 months x 5 days.
#
#   We emulate it with leave-one-year-out (LOYO) CV over 2005-2014:
#     * training data = the other 9 years; the held-out year is blanked to NaN (calendar kept,
#       so lags stay honest), and training origins whose window [t-14, t+5] touches the held-out
#       year are dropped (no leakage across the year boundary through autocorrelation);
#     * training origins = *every* eligible day (not just the 15th) -> ~3300 samples/fold;
#     * test view = only days 1..15 of each month of the held-out year (exactly what the
#       validation data will look like), predicting from the 15th.
#
#   Protocol-only scoring gives 2700 predictions per year but only 12 origins, so it is noisy.
#   ``eval_origins="all"`` scores every day of the held-out year instead (same models, ~30x more
#   origins) -- use it for model selection, and protocol scoring as the headline number.
# ==================================================================================================

def protocol_origins(years, day: int = config.ORIGIN_DAY) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(y, m, day) for y in years for m in range(1, 13)],
                            name="origin")


def validation_view(wide: pd.DataFrame, year: int, last_day: int = config.ORIGIN_DAY) -> pd.DataFrame:
    """What the validation data will look like: only days 1..15 of each month of `year`."""
    keep = (wide.index.year == year) & (wide.index.day <= last_day)
    return wide.where(pd.Series(keep, index=wide.index), axis=0)


def train_origins(wide: pd.DataFrame, exclude_year: int | None,
                  history: int = config.HISTORY_DAYS, max_h: int = max(config.HORIZONS)) -> pd.DatetimeIndex:
    d = wide.index
    ok = (d >= d.min() + pd.Timedelta(days=history - 1)) & (d <= d.max() - pd.Timedelta(days=max_h))
    if exclude_year is not None:
        lo = pd.Timestamp(exclude_year, 1, 1) - pd.Timedelta(days=max_h)
        hi = pd.Timestamp(exclude_year, 12, 31) + pd.Timedelta(days=history - 1)
        ok &= ~((d >= lo) & (d <= hi))
    return d[ok]


def attach_truth(preds: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    truth = wide.stack(["station", "var"]).rename("y").reset_index().rename(columns={"date": "target_date"})
    out = preds.merge(truth, on=["target_date", "station", "var"], how="left")
    out["err"] = out["pred"] - out["y"]
    return out


def backtest(make_model: Callable[[], object], wide: pd.DataFrame,
             test_years=config.TRAIN_YEARS, eval_origins: str = "protocol",
             verbose: bool = True) -> pd.DataFrame:
    """LOYO backtest. `make_model` is a zero-arg factory returning a fresh Forecaster."""
    out = []
    for yr in test_years:
        t0 = time.time()
        wide_tr = wide.copy()
        wide_tr.loc[wide_tr.index.year == yr] = np.nan
        model = make_model().fit(wide_tr, train_origins(wide, exclude_year=yr))
        if eval_origins == "protocol":
            origins = protocol_origins([yr])
            view = validation_view(wide, yr)
        elif eval_origins == "all":
            d = wide.index
            origins = d[(d.year == yr) & (d + pd.Timedelta(days=max(config.HORIZONS)) <= d.max())]
            view = wide.where(pd.Series(wide.index.year == yr, index=wide.index), axis=0)
        else:
            raise ValueError(eval_origins)
        p = model.predict(view, origins)
        p["test_year"] = yr
        out.append(p)
        if verbose:
            print(f"  {getattr(model, 'name', 'model')}: {yr} done in {time.time() - t0:.1f}s")
    preds = attach_truth(pd.concat(out, ignore_index=True), wide)
    # last-day origins can target 2015 (no truth) in 'all' mode
    return preds.dropna(subset=["y"])


def score(preds: pd.DataFrame, by=None) -> pd.DataFrame:
    """MSE / RMSE / bias / n, optionally grouped (e.g. by=['horizon'] or ['station','var'])."""
    g = preds.groupby(by) if by else preds.assign(_all="all").groupby("_all")
    res = g["err"].agg(mse=lambda e: np.mean(e ** 2), bias="mean", n="size")
    res["rmse"] = np.sqrt(res["mse"])
    return res[["mse", "rmse", "bias", "n"]]


def compare(results: dict[str, pd.DataFrame], by=None) -> pd.DataFrame:
    """Side-by-side MSE for several backtest outputs: {name: preds}."""
    return pd.concat({k: score(v, by)["mse"] for k, v in results.items()}, axis=1)


def cached_backtest(name: str, make_model: Callable[[], object], wide: pd.DataFrame,
                    refresh: bool = False, **kw) -> pd.DataFrame:
    """backtest() with a parquet cache under data/processed/backtests/<name>.parquet.
    Change `name` whenever the model/config changes (or pass refresh=True)."""
    path = config.PROCESSED_DIR / "backtests" / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    preds = backtest(make_model, wide, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(path, index=False)
    return preds


# ==================================================================================================
# selection
#   Feature identification with LightGBM (exploration only; final models are regressions).
#
#   To keep the downstream regression comparison honest, importances are computed from models fit on
#   SELECTION_YEARS only, and regression variants are then compared on EVAL_YEARS (LOYO test years that
#   the selection step never saw).
# ==================================================================================================

SELECTION_YEARS = [2005, 2006, 2007, 2008, 2009]
EVAL_YEARS = [2010, 2011, 2012, 2013, 2014]

LGBM_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5.0,
                   importance_type="gain", verbose=-1, n_jobs=-1)


def selection_data(wide, years=SELECTION_YEARS, spec: FeatureSpec | None = None,
                   stations=config.TARGET_STATIONS):
    """Features/targets (anomaly space) restricted to `years`; climatology fit on those years only."""
    spec = spec or FeatureSpec()
    w = wide.where(pd.Series(wide.index.year.isin(years), index=wide.index), axis=0)
    anom = Climatology().fit(w).anomalies(w)
    orig = train_origins(wide, exclude_year=None)
    orig = orig[orig.year.isin(years)
                & (orig - pd.Timedelta(days=config.HISTORY_DAYS - 1)).year.isin(years)
                & (orig + pd.Timedelta(days=max(config.HORIZONS))).year.isin(years)]
    return make_features(anom, orig, spec, stations), make_targets(anom, orig, stations)


def lgbm_importance(wide, years=SELECTION_YEARS, spec: FeatureSpec | None = None,
                    outputs=None, params: dict | None = None, cache: str | None = "lgbm_gain_2005_2009",
                    verbose: bool = True) -> pd.DataFrame:
    """Gain importance: rows = features, columns = (station, var, horizon). Normalized to sum to 1
    per output. Cached under data/processed/."""
    path = config.PROCESSED_DIR / f"{cache}.parquet" if cache else None
    if path is not None and path.exists():
        imp = pd.read_parquet(path)
        imp.columns = pd.MultiIndex.from_tuples(
            [(s, v, int(h)) for s, v, h in (c.split("|") for c in imp.columns)],
            names=["station", "var", "horizon"])
        return imp
    import lightgbm as lgb
    X, Y = selection_data(wide, years, spec)
    outputs = outputs or list(Y.columns)
    Xn = X.to_numpy(dtype=np.float32)
    out = {}
    for i, c in enumerate(outputs):
        y = Y[c].to_numpy()
        m = ~np.isnan(y)
        mdl = lgb.LGBMRegressor(**{**LGBM_PARAMS, **(params or {})}).fit(Xn[m], y[m])
        g = mdl.booster_.feature_importance("gain")
        out[c] = g / g.sum()
        if verbose and (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(outputs)} outputs")
    imp = pd.DataFrame(out, index=X.columns)
    imp.columns = pd.MultiIndex.from_tuples(imp.columns, names=["station", "var", "horizon"])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = imp.copy()
        flat.columns = [f"{s}|{v}|{h}" for s, v, h in imp.columns]
        flat.to_parquet(path)
    return imp


def top_k(imp: pd.DataFrame, k: int) -> dict:
    """{(station, var, horizon): [top-k feature names]} from an importance frame."""
    return {c: list(imp[c].nlargest(k).index) for c in imp.columns}


def parse_feature(name: str) -> dict:
    """'DEN_pmean_l1' -> {station: DEN, var: pmean, kind: lag, lag: 1}; seasonal terms -> station None."""
    parts = name.split("_")
    if len(parts) < 3:
        return {"station": None, "var": name, "kind": "season", "lag": None}
    st, var, tag = parts[0], "_".join(parts[1:-1]), parts[-1]
    kind = "lag" if tag.startswith("l") else "roll"
    return {"station": st, "var": var, "kind": kind, "lag": int(tag[1:]) if kind == "lag" else None}


def aggregate(imp: pd.DataFrame, by: str = "var") -> pd.DataFrame:
    """Sum importances over features grouped by 'var', 'station', 'lag' or 'kind'."""
    meta = pd.DataFrame([parse_feature(f) for f in imp.index], index=imp.index)
    key = meta[by].fillna("season" if by != "lag" else -1)
    return imp.groupby(key.to_numpy()).sum()


# ==================================================================================================
# research
#   Helpers for reading the research backtests (ridge-path experiments) without loading every
#   prediction into memory, and for 'tune on 2005-09, report on 2010-14' summaries.
# ==================================================================================================

BT_DIR = config.PROCESSED_DIR / "backtests"


def _path(name: str) -> Path:
    return BT_DIR / f"{name}.parquet"


def mse_table(name: str) -> pd.DataFrame:
    """MSE by (split, alpha, horizon) for a cached path experiment (columns read selectively)."""
    cols = ["horizon", "test_year", "err"]
    has_alpha = "alpha" in ds.dataset(_path(name)).schema.names
    d = ds.dataset(_path(name)).to_table(columns=cols + (["alpha"] if has_alpha else [])).to_pandas()
    if not has_alpha:
        d["alpha"] = np.nan
    d["split"] = np.where(d.test_year.isin(SELECTION_YEARS), "tune", "eval")
    return (d.err ** 2).groupby([d.split, d.alpha.fillna(-1), d.horizon]).mean().rename("mse").reset_index()


def tuned(name: str) -> tuple[pd.Series, dict]:
    """Pick alpha per horizon on the tune folds; return (eval-fold MSE by horizon, chosen alphas)."""
    t = mse_table(name)
    tune = t[t.split == "tune"].pivot(index="alpha", columns="horizon", values="mse")
    ev = t[t.split == "eval"].pivot(index="alpha", columns="horizon", values="mse")
    best = tune.idxmin().to_dict()
    return pd.Series({h: ev.loc[a, h] for h, a in best.items()}), best


def preds_at(name: str, alphas: dict | float | None = None, columns=None) -> pd.DataFrame:
    """Predictions of a path experiment at a chosen alpha (scalar or {horizon: alpha})."""
    columns = columns or ["origin", "target_date", "station", "var", "horizon", "test_year", "pred", "y", "err"]
    dset = ds.dataset(_path(name))
    has_alpha = "alpha" in dset.schema.names
    d = dset.to_table(columns=columns + (["alpha"] if has_alpha else [])).to_pandas()
    if has_alpha and alphas is not None:
        if isinstance(alphas, dict):
            d = d[d.alpha == d.horizon.map(alphas)]
        else:
            d = d[d.alpha == alphas]
        d = d.drop(columns="alpha")
    return d.reset_index(drop=True)


# ==================================================================================================
# experiment registry: every cached backtest the notebook reads.  `python -m wx research [group ...]`
#   Each run is cached at data/processed/backtests/<name>.parquet (re-running is a no-op).
#   Path experiments fit the whole ridge path in one SVD and carry an 'alpha' column.
# ==================================================================================================

RIDGE_ALPHAS = [1e-4, 10, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
SMALL_ALPHAS = [1e-4, 10, 30, 100, 300, 1000, 3000, 10000]
GROUPS = ("baselines", "ols", "local", "pooled", "basis", "pcr", "seasonal", "selected", "final")


def _own_features(spec=None):
    """Feature names that use ONLY the target airport's own data (a fully local model)."""
    spec = spec or FeatureSpec()
    out = {}
    for s in config.TARGET_STATIONS:
        f = [f"{s}_{v}_l{l}" for v in spec.spatial_vars for l in spec.spatial_lags]
        f += [f"{s}_tmean_l{l}" for l in spec.spatial_lags]
        f += [f"{s}_{v}_l{l}" for v in config.TARGETS for l in spec.target_lags if l not in spec.spatial_lags]
        f += [f"{s}_{v}_r{spec.roll_window}" for v in spec.roll_vars]
        f += ["cos1", "sin1", "cos2", "sin2"]
        for v in config.TARGETS:
            for h in config.HORIZONS:
                out[(s, v, h)] = list(dict.fromkeys(f))
    return out


def _knn_features(k, spec=None):
    """Own features + the same lag-0/1 spatial vars at the k nearest stations."""
    from .models import nearest
    spec = spec or FeatureSpec()
    out = {}
    for (s, v, h), f in _own_features(spec).items():
        out[(s, v, h)] = f + [f"{n}_{var}_l{l}" for n in nearest(s, k) for var in spec.spatial_vars
                              for l in spec.spatial_lags]
    return out


def _tuned_grid(fmt: str, grid) -> dict:
    """{horizon: grid value} minimizing tune-fold (2005-09) MSE over the cached runs fmt.format(g)."""
    t = pd.concat({g: mse_table(fmt.format(g)).query("split == 'tune'").set_index("horizon")["mse"]
                   for g in grid}, axis=1)
    return t.idxmin(axis=1).to_dict()


def experiment_registry(group: str) -> dict:
    """{cache name: zero-arg model factory}; insertion order matters (sweeps before their tuned run)."""
    from . import models as M
    E = {}
    if group == "baselines":
        for k, f in {"climatology": M.ClimatologyForecaster, "persistence": M.PersistenceForecaster,
                     "damped_anomaly": M.DampedAnomalyForecaster}.items():
            E[f"{k}_all"] = f
            E[f"{k}_protocol"] = (f, "protocol")
    elif group == "ols":
        E["path_ridge_full"] = lambda: M.RidgePathForecaster(alphas=RIDGE_ALPHAS)
        E["path_ridge_lags01"] = lambda: M.RidgePathForecaster(alphas=RIDGE_ALPHAS[3:], spec=FeatureSpec(target_lags=(0, 1)))
    elif group == "local":
        E["path_local_own"] = lambda: M.SelectedRegressionForecaster(_own_features(), alpha=SMALL_ALPHAS)
        for k in (5, 10, 20):
            E[f"path_local_knn{k}"] = lambda k=k: M.SelectedRegressionForecaster(_knn_features(k), alpha=SMALL_ALPHAS)
    elif group == "pooled":
        E["path_rel_local"] = lambda: M.PooledRidgeForecaster("local", alpha=SMALL_ALPHAS[1:])
        E["path_rel_pooled"] = lambda: M.PooledRidgeForecaster("pooled", alpha=[10, 100, 1000, 3000, 10000, 30000, 100000])
        for a in (100, 1000):
            E[f"path_rel_partial_base{a}"] = lambda a=a: M.PooledRidgeForecaster(
                "partial", alpha=a, alpha_dev=[100, 300, 1000, 3000, 10000, 30000, 100000])
    elif group == "basis":
        E["path_ridge_wls"] = lambda: M.RidgePathForecaster(alphas=RIDGE_ALPHAS[3:], weight="month")
        E["path_ridge_clip"] = lambda: M.RidgePathForecaster(alphas=RIDGE_ALPHAS[3:], clip_q=0.01)
        E["path_ridge_hinge"] = lambda: M.RidgePathForecaster(alphas=RIDGE_ALPHAS[3:], hinge=True)
    elif group == "pcr":
        ks = [10, 25, 50, 100, 200, 400]
        for k in ks:
            E[f"pcr_k{k}_all"] = lambda k=k: M.PCRForecaster(n_components=k)
        E["pcr_tuned0509_all"] = lambda: M.PCRForecaster(n_components=_tuned_grid("pcr_k{}_all", ks))
    elif group == "seasonal":
        al = [10000, 30000, 100000]
        for a in al:
            E[f"ridge_season1_a{a}_all"] = lambda a=a: M.RidgeForecaster(alpha=a, season_interact=1)
        E["ridge_season1_tuned0509_all"] = lambda: M.RidgeForecaster(
            alpha=_tuned_grid("ridge_season1_a{}_all", al), season_interact=1)
    elif group == "selected":
        def sel(k):
            return lambda: M.SelectedRegressionForecaster(top_k(lgbm_importance(load_weather_cached()), k),
                                                          alpha=[30, 100, 300, 1000, 3000, 10000])
        for k in (100, 200, 400):
            E[f"path_selridge_k{k}"] = sel(k)
    elif group == "final":
        E["final_all"] = M.final_model
        E["final_protocol"] = (M.final_model, "protocol")
    else:
        raise ValueError(f"unknown group {group!r}; choose from {GROUPS}")
    return E


def load_weather_cached():
    from .data import load_weather
    return load_weather()


def run_experiments(groups=GROUPS):
    wide = load_weather_cached()
    for g in groups:
        for name, spec in experiment_registry(g).items():
            factory, mode = spec if isinstance(spec, tuple) else (spec, "all")
            t = time.time()
            cached = _path(name).exists()
            cached_backtest(name, factory, wide, eval_origins=mode, verbose=False)
            print(f"[{g}] {name}: {'cached' if cached else f'{time.time() - t:.0f}s'}", flush=True)


# ==================================================================================================
# post-hoc analyses (cached tables under data/processed/analysis/).  `python -m wx analysis`
#   All three use the same fast setup: the per-airport ridge component on EVERY origin, leave-one-
#   year-out, climatology fit once on all years (a negligible leak, same for every variant compared).
# ==================================================================================================

AN_DIR = config.PROCESSED_DIR / "analysis"
FINAL_RIDGE_ALPHA = {1: 3000, 2: 3000, 3: 10000, 4: 10000, 5: 30000}
# Operational NWS max/min-temperature forecasts, same era as the data, MAE (deg F) read off the published
# charts and converted with MSE ~ (pi/2) MAE^2 (normal errors; heavier tails -> true MSE ~10-20% higher).
# Days 1-2: Ruth et al. 2009 (Wea. Forecasting 24, Figs. 3-4; 79 US stations, 2006-07).
# Days 4-5: Schenk 2006 (MDL Office Note 06-01, Fig. 2; 217 western US stations, 2005-06). Day 3 interpolated.
NWS_MAE = {1: 2.4, 2: 2.9, 3: 3.4, 4: 4.0, 5: 4.4}
NWS_MSE = {h: round(np.pi / 2 * m ** 2, 1) for h, m in NWS_MAE.items()}


def _cached_tables(name: str, compute: Callable[[], dict], refresh: bool = False) -> dict:
    d = AN_DIR / name
    if d.exists() and not refresh:
        return {p.stem: pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))}
    out = compute()
    d.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_parquet(d / f"{k}.parquet")
    return out


class _Design:
    """X (all-station anomaly features), Y (target anomalies) on every origin, plus LOYO helpers."""

    def __init__(self, spec=None, extra: Callable | None = None):
        self.wide = load_weather_cached()
        self.clim = Climatology(3).fit(self.wide)
        self.anom = self.clim.anomalies(self.wide)
        d = self.wide.index
        origins = d[(d >= d.min() + pd.Timedelta(days=config.HISTORY_DAYS - 1)) & (d <= d.max() - pd.Timedelta(days=5))]
        X = make_features(self.anom, origins, spec or FeatureSpec(target_lags=(0, 1)))
        Y = make_targets(self.anom, origins)
        ok = Y.notna().all(axis=1).to_numpy()
        self.Xdf, self.Y, self.org = X[ok], Y.to_numpy()[ok], origins[ok]
        self.all_origins = origins
        self.H = Y.columns.get_level_values("horizon").to_numpy()
        self.cols = list(Y.columns)
        self.year = self.org.year.to_numpy()
        self.win = np.stack([(self.org - pd.Timedelta(days=config.HISTORY_DAYS - 1)).year, (self.org + pd.Timedelta(days=5)).year])

    def train_mask(self, years):
        return np.isin(self.win[0], years) & np.isin(self.win[1], years)

    @staticmethod
    def path(Xtr, Ytr, Xte, alphas):
        """Ridge predictions on Xte for every alpha (standardized X, unpenalized intercept, one SVD)."""
        m, s = Xtr.mean(0), Xtr.std(0)
        s[s == 0] = 1
        U, sv, Vt = np.linalg.svd((Xtr - m) / s, full_matrices=False)
        ym = Ytr.mean(0)
        UtY, BV = U.T @ (Ytr - ym), ((Xte - m) / s) @ Vt.T
        return {a: ym + BV @ ((sv / (sv ** 2 + a))[:, None] * UtY) for a in alphas}


def linear_floor(refresh: bool = False) -> dict:
    """Surrogate Bayes floor. If anomalies are jointly Gaussian, the Bayes predictor is linear in the
    features, so the floor is the MSE of the best linear predictor with unlimited data. Two estimates:
      gaussian:   residual variance RSS/(n - df) of the all-data fit (optimistic: overlapping windows
                  are not independent, so in-sample fits absorb some noise) -> lower bracket;
      learning:   test MSE (folds 2010-14) of ridge trained on k = 1..9 years, oracle alpha -> how much
                  more data would still buy."""
    def compute():
        D = _Design()
        X, Y, H = D.Xdf.to_numpy(), D.Y, D.H
        Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        U, sv, _ = np.linalg.svd(Z, full_matrices=False)
        Yc = Y - Y.mean(0)
        UtY = U.T @ Yc
        n = len(Z)
        g = []
        for a in [1e-6, 100, 1000, 10000]:
            f = sv ** 2 / (sv ** 2 + a)
            rss = ((Yc - U @ (f[:, None] * UtY)) ** 2).sum(0)
            for h in config.HORIZONS:
                g.append(dict(alpha=a, df=f.sum() + 1, horizon=h, mse=float((rss[H == h] / (n - f.sum() - 1)).mean())))
        rng = np.random.default_rng(0)
        alphas = [300, 1000, 3000, 10000, 30000, 100000]
        lc = []
        for test in EVAL_YEARS:
            te = D.year == test
            others = [y for y in config.TRAIN_YEARS if y != test]
            for k in (1, 2, 3, 5, 7, 9):
                draws = [others] if k == 9 else [list(rng.choice(others, k, replace=False)) for _ in range(3)]
                for ys in draws:
                    tr = D.train_mask(ys)
                    for a, p in D.path(X[tr], Y[tr], X[te], alphas).items():
                        e2 = (p - Y[te]) ** 2
                        for h in config.HORIZONS:
                            lc.append(dict(years=k, n=int(tr.sum()), alpha=a, horizon=h, mse=e2[:, H == h].mean()))
        lc = pd.DataFrame(lc).groupby(["years", "horizon", "alpha"]).mse.mean().reset_index()
        lc = lc.loc[lc.groupby(["years", "horizon"]).mse.idxmin()].reset_index(drop=True)
        return {"gaussian": pd.DataFrame(g), "learning": lc}
    return _cached_tables("linear_floor", compute, refresh)


def diagnostics(refresh: bool = False) -> dict:
    """Regression diagnostics of the final model / its ridge component (course: diagnostics, prediction):
    bias and calibration of the backtest residuals, multicollinearity (VIF), alpha by iid LOO/GCV vs
    year-blocked CV, coefficient stability across folds, influence (leverage, Cook's distance)."""
    def compute():
        out = {}
        d = pd.read_parquet(BT_DIR / "final_all.parquet").dropna(subset=["err"])
        # bias by horizon with SE from the 10 year-level means
        g = d.groupby(["horizon", "test_year"]).err.mean().groupby("horizon")
        out["bias"] = pd.DataFrame({"bias": g.mean(), "se": g.std() / np.sqrt(10)}).reset_index()
        bsv = d.groupby(["station", "var", "test_year"]).err.mean().groupby(["station", "var"])
        out["bias_station"] = (bsv.mean() / (bsv.std() / np.sqrt(10))).rename("t").reset_index()
        # calibration slope of actual on predicted anomaly; honest (other-years) rescaling
        clim = Climatology(3).fit(load_weather_cached())
        cl = clim.predict(pd.DatetimeIndex(sorted(d.target_date.unique())))
        cl = cl.stack(["station", "var"], future_stack=True).rename("clim").reset_index()
        cl.columns = ["target_date", "station", "var", "clim"]
        d = d.merge(cl, on=["target_date", "station", "var"])
        pa, ya = d.pred - d.clim, d.y - d.clim
        rows = []
        for h in config.HORIZONS:
            m = (d.horizon == h).to_numpy()
            num = (pa[m] * ya[m]).groupby(d.test_year[m]).sum()
            den = (pa[m] ** 2).groupby(d.test_year[m]).sum()
            b_loo = ((num.sum() - num) / (den.sum() - den)).reindex(d.test_year[m]).to_numpy()
            rows.append(dict(horizon=h, slope=num.sum() / den.sum(), mse=float((d.err[m] ** 2).mean()),
                             mse_rescaled=float(((b_loo * pa[m] - ya[m]) ** 2).mean())))
        out["calibration"] = pd.DataFrame(rows)
        out["worst"] = d.reindex(d.err.abs().sort_values(ascending=False).index).head(10)[
            ["origin", "target_date", "station", "var", "horizon", "pred", "y", "err"]].reset_index(drop=True)
        # design matrix: conditioning + VIF
        D = _Design()
        X, Y, H = D.Xdf.to_numpy(), D.Y, D.H
        n = len(X)
        Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
        U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
        ev = sv ** 2 / n
        keep = ev > 1e-12 * ev.max()                   # LCK precip is constant (all 0) -> exact null direction
        vif = pd.Series((Vt[keep].T ** 2 / ev[keep]).sum(1), index=D.Xdf.columns)
        vif[(X.std(0) == 0)] = np.nan
        fam = vif.index.str.replace(r"^[A-Z]{3}_", "", regex=True)
        out["vif"] = vif.groupby(fam).median().sort_values(ascending=False).rename("median_vif").reset_index()
        out["vif_summary"] = pd.DataFrame([dict(n=n, p=X.shape[1], constant_cols=int((X.std(0) == 0).sum()),
                                                median=vif.median(), share_gt10=(vif > 10).mean(),
                                                share_gt100=(vif > 100).mean())])
        # alpha chosen by train / closed-form LOO (PRESS) / GCV vs year-blocked LOYO
        Yc = Y - Y.mean(0)
        UtY = U.T @ Yc
        rows = []
        for a in [100, 300, 1000, 3000, 10000, 30000, 100000]:
            f = sv ** 2 / (sv ** 2 + a)
            E = Yc - U @ (f[:, None] * UtY)
            hii = (U ** 2 * f).sum(1) + 1 / n
            for h in config.HORIZONS:
                e = E[:, H == h]
                rows.append(dict(alpha=a, horizon=h, edf=f.sum(), train=(e ** 2).mean(),
                                 loo=((e / (1 - hii)[:, None]) ** 2).mean(), gcv=(e ** 2).mean() / (1 - (f.sum() + 1) / n) ** 2))
        cv = pd.DataFrame(rows)
        loyo = mse_table("path_ridge_lags01").query("split == 'eval'").rename(columns={"mse": "loyo"})
        out["alpha_cv"] = cv.merge(loyo[["alpha", "horizon", "loyo"]], on=["alpha", "horizon"], how="left")
        # coefficient stability across the 10 LOYO training sets (ridge at the final alphas vs OLS)
        rows, coefs = [], {}
        for test in config.TRAIN_YEARS:
            tr = D.train_mask([y for y in config.TRAIN_YEARS if y != test])
            Zt = (X[tr] - X[tr].mean(0)) / np.where(X[tr].std(0) == 0, 1, X[tr].std(0))
            Ut, st, Vtt = np.linalg.svd(Zt, full_matrices=False)
            for h in (1, 5):
                Yh = Y[tr][:, H == h] - Y[tr][:, H == h].mean(0)
                for lab, a in (("ridge", FINAL_RIDGE_ALPHA[h]), ("OLS", 1e-6)):
                    coefs.setdefault((h, lab), []).append(Vtt.T @ ((st / (st ** 2 + a))[:, None] * (Ut.T @ Yh)))
        for (h, lab), C in coefs.items():
            C = np.stack(C)
            cors = [np.corrcoef(C[i, :, k], C[j, :, k])[0, 1] for k in range(C.shape[2])
                    for i in range(10) for j in range(i + 1, 10)]
            top = np.argsort(-np.abs(C.mean(0)), axis=0)[:20]
            sign = np.mean([np.mean(np.sign(C[:, top[:, k], k]) == np.sign(C[:, top[:, k], k].mean(0)))
                            for k in range(C.shape[2])])
            rows.append(dict(horizon=h, fit=lab, fold_corr=np.mean(cors), top20_sign_agree=sign))
        out["coef_stability"] = pd.DataFrame(rows)
        C1 = np.stack(coefs[(1, "ridge")])
        k = [c for c in D.cols if c[2] == 1].index(("DTW", "tmax", 1))
        m, s = C1[:, :, k].mean(0), C1[:, :, k].std(0)
        top = np.argsort(-np.abs(m))[:10]
        out["coef_dtw_tmax_h1"] = pd.DataFrame({"feature": D.Xdf.columns[top], "coef": m[top], "sd_over_folds": s[top]})
        # influence: leverage + Cook's distance (h=1 fit, alpha 3000)
        f = sv ** 2 / (sv ** 2 + FINAL_RIDGE_ALPHA[1])
        hii = (U ** 2 * f).sum(1) + 1 / n
        E1 = (Yc - U @ (f[:, None] * UtY))[:, H == 1]
        cook = (E1 ** 2).mean(1) * hii / (1 - hii) ** 2
        out["influence"] = (pd.DataFrame({"date": D.org, "leverage": hii, "resid_ms": (E1 ** 2).mean(1), "cook": cook})
                            .sort_values("cook", ascending=False).head(10).reset_index(drop=True))
        return out
    return _cached_tables("diagnostics", compute, refresh)


def _snow_features(D: _Design) -> pd.DataFrame:
    """Degree-day snowpack proxy per station, run only inside the 15-day window (all the validation
    data allows): pack <- max(pack + snow_WE - 0.05*max(tmax-32, 0), 0) over days t-14..t."""
    W, st = config.HISTORY_DAYS, config.ALL_STATIONS
    get = lambda v: D.wide.xs(v, axis=1, level="var").reindex(columns=st)
    snow = get("ev_snow").fillna(0).to_numpy()
    we = snow * np.maximum(get("precip").fillna(0).to_numpy(), 0.01 * snow)
    melt = 0.05 * np.maximum(np.nan_to_num(get("tmax").to_numpy(), nan=32.0) - 32.0, 0)
    pos = D.wide.index.get_indexer(D.all_origins)
    pack = np.zeros((len(pos), len(st)))
    for off in range(W - 1, -1, -1):
        pack = np.maximum(pack + we[pos - off] - melt[pos - off], 0)
    return pd.DataFrame(pack, index=D.all_origins, columns=[f"{s}_snowpack" for s in st])


def _advection_features(D: _Design, R: float = 900.0) -> pd.DataFrame:
    """-(u dT/dx + v dT/dy) at each target airport, today: regional mean wind times the gradient of a
    least-squares plane fit to tmean / dpmean at stations within R km (wind x gradient is a product
    of inputs, so a linear ridge cannot form it from the raw features)."""
    from .models import _haversine_bearing
    st = config.ALL_STATIONS
    lat = np.array([config.STATION_COORDS[s][0] for s in st])
    lon = np.array([config.STATION_COORDS[s][1] for s in st])
    get = lambda v: D.wide.xs(v, axis=1, level="var").reindex(columns=st)
    U, V = get("u"), get("v")
    f = {}
    for s in config.TARGET_STATIONS:
        dist, brg = _haversine_bearing(*config.STATION_COORDS[s], lat, lon)
        nb = dist < R
        A = np.column_stack([np.ones(nb.sum()), dist[nb] * np.sin(np.radians(brg[nb])) / 100,
                             dist[nb] * np.cos(np.radians(brg[nb])) / 100])
        names = np.array(st)[nb]
        for var in ("tmean", "dpmean"):
            T = get(var)[names].to_numpy()
            gx, gy = np.full(len(T), np.nan), np.full(len(T), np.nan)
            for t in range(len(T)):
                m = ~np.isnan(T[t])
                if m.sum() >= 4:
                    _, gx[t], gy[t] = np.linalg.lstsq(A[m], T[t, m], rcond=None)[0]
            adv = -(U[names].mean(axis=1).to_numpy() * gx + V[names].mean(axis=1).to_numpy() * gy)
            f[f"{s}_{var}_adv_l0"] = pd.Series(adv, index=D.wide.index).reindex(D.all_origins).to_numpy()
    return pd.DataFrame(f, index=D.all_origins)


def feature_trials(refresh: bool = False) -> dict:
    """Physically motivated features tried after the main study (snow cover, temperature advection),
    added to the per-airport ridge; alpha tuned on folds 2005-09, MSE reported on folds 2010-14."""
    def compute():
        D = _Design()
        base = D.Xdf
        ok = D.Xdf.index
        snow = _snow_features(D).reindex(ok)
        snowy = [f"{s}_snowpack" for s in config.TARGET_STATIONS if D.wide[(s, "ev_snow")].mean() > 0.03]
        adv = _advection_features(D).reindex(ok)
        variants = {"base ridge": base, "+ snowpack, all 98 airports": pd.concat([base, snow], axis=1),
                    "+ snowpack, snowy target airports": pd.concat([base, snow[snowy]], axis=1),
                    "+ advection (wind x gradient), today": pd.concat([base, adv], axis=1)}
        alphas = [1000, 3000, 10000, 30000, 100000]
        rows = []
        for name, Xv in variants.items():
            X = Xv.fillna(0.0).to_numpy()
            for test in config.TRAIN_YEARS:
                te = D.year == test
                tr = D.train_mask([y for y in config.TRAIN_YEARS if y != test])
                for a, p in D.path(X[tr], D.Y[tr], X[te], alphas).items():
                    e2 = (p - D.Y[te]) ** 2
                    for h in config.HORIZONS:
                        rows.append(dict(variant=name, test_year=test, alpha=a, horizon=h, mse=e2[:, D.H == h].mean()))
        r = pd.DataFrame(rows)
        r["split"] = np.where(r.test_year.isin(SELECTION_YEARS), "tune", "eval")
        best = (r[r.split == "tune"].groupby(["variant", "horizon", "alpha"]).mse.mean().reset_index())
        best = best.loc[best.groupby(["variant", "horizon"]).mse.idxmin(), ["variant", "horizon", "alpha"]]
        ev = r[r.split == "eval"].merge(best, on=["variant", "horizon", "alpha"])
        return {"by_horizon": ev.groupby(["variant", "horizon"]).mse.mean().reset_index(),
                "by_year": ev.groupby(["variant", "test_year"]).mse.mean().reset_index()}
    return _cached_tables("feature_trials", compute, refresh)
