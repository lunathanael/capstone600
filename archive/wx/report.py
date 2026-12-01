"""Charts and tables for analysis.ipynb: shared style (validated palette) + one method per chart.
Titles carry the takeaway; every PNG is also written to figures/ for the slides. All model results are
read from the backtest cache (data/processed/), so the notebook runs in a couple of minutes.
"""
from __future__ import annotations

from functools import cached_property

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config, models
from .data import Climatology, load_weather
from .evaluate import (EVAL_YEARS, SELECTION_YEARS, _path, cached_backtest, compare, mse_table,
                       preds_at, score, train_origins, tuned)
from .models import FeatureSpec, make_features


# ==================================================================================================
# plotting
#   Shared matplotlib styling + a few reusable plots.
#
#   Palette = the validated reference palette (dataviz skill): fixed categorical order,
#   single-hue sequential blue, blue<->red diverging with a gray midpoint.
#   Rule of thumb used in the notebooks: <= 4 colored series per axes; more -> small multiples
#   or a heatmap.
# ==================================================================================================

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
NEUTRAL = "#f0efec"

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#184f95", "#3987e5", "#9ec5f4", NEUTRAL, "#f4a3a2", "#e34948", "#a32a2a"])

# fixed colour per model so a model keeps its colour across every chart
MODEL_COLORS = {"climatology": SERIES[0], "persistence": SERIES[1], "damped_anomaly": SERIES[2],
                "ridge": SERIES[6], "lgbm": SERIES[3], "blend": SERIES[7]}


def use_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 110, "font.size": 9,
    })


def station_map(ax, values: dict, title: str = "", cmap=DIVERGING, vmin=-1, vmax=1,
                highlight: str | None = None, cbar_label: str = ""):
    """Scatter stations at (lon, lat), coloured by value. No basemap -- it's a sketch of the
    spatial pattern, not cartography."""
    st = [s for s in values if s in config.STATION_COORDS]
    lat = np.array([config.STATION_COORDS[s][0] for s in st])
    lon = np.array([config.STATION_COORDS[s][1] for s in st])
    val = np.array([values[s] for s in st], dtype=float)
    sc = ax.scatter(lon, lat, c=val, cmap=cmap, vmin=vmin, vmax=vmax, s=46,
                    edgecolors=SURFACE, linewidths=1.0, zorder=3)
    if highlight and highlight in config.STATION_COORDS:
        y, x = config.STATION_COORDS[highlight]
        ax.scatter([x], [y], s=150, facecolors="none", edgecolors=TEXT, linewidths=1.5, zorder=4)
        east = x > -80  # keep the label inside the axes for east-coast stations
        ax.annotate(highlight, (x, y), xytext=(-8 if east else 6, 6), textcoords="offset points",
                    ha="right" if east else "left", fontsize=8, color=TEXT)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect(1.25)
    cb = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8, color=TEXT2)
    return sc


def heatmap(ax, df, cmap=SEQ_BLUE, fmt="{:.0f}", vmin=None, vmax=None, annotate=True, cbar_label=""):
    """Annotated heatmap of a DataFrame (rows x cols). Text in ink colours, never the cell colour."""
    a = df.to_numpy(dtype=float)
    im = ax.imshow(a, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(df.shape[1]), [str(c) for c in df.columns])
    ax.set_yticks(range(df.shape[0]), [str(r) for r in df.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        lo, hi = np.nanmin(a) if vmin is None else vmin, np.nanmax(a) if vmax is None else vmax
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                if np.isfinite(a[i, j]):
                    dark = (a[i, j] - lo) / (hi - lo + 1e-12) > 0.6
                    ax.text(j, i, fmt.format(a[i, j]), ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if dark else TEXT)
    cb = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8, color=TEXT2)
    return im


def savefig(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# ==================================================================================================
# report
#   Figures for deliverables/capstone_analysis.ipynb. One function per chart; titles carry the takeaway.
#   All model results are read from the backtest cache (data/processed/backtests).
# ==================================================================================================

T = config.TARGET_STATIONS
MONTHS = list("JFMAMJJASOND")
HZ_COLORS = {1: SEQ_BLUE(0.35), 3: SEQ_BLUE(0.65), 5: SEQ_BLUE(0.95)}
C_FINAL, C_RIDGE, C_POOL = SERIES[7], SERIES[6], SERIES[0]   # fixed identity across charts


def _suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold", fontsize=12)


class Report:
    def __init__(self):
        use_style()
        self.wide, self.log = load_weather(return_log=True)

    # ---- shared data ------------------------------------------------------------------------
    @cached_property
    def clim(self):
        return Climatology().fit(self.wide)

    @cached_property
    def anom(self):
        return self.clim.anomalies(self.wide)

    def _lead_corr(self, target, h, var="tmean", src_var="tmean"):
        A = self.anom
        return A.xs(src_var, axis=1, level="var").corrwith(A[(target, var)].shift(-h)).to_dict()

    @cached_property
    def final_protocol(self):
        return cached_backtest("final_protocol", models.final_model, self.wide, eval_origins="protocol", verbose=False)

    # ---- 1. data ------------------------------------------------------------------------------
    def cleaning(self):
        lg = self.log.assign(rule=self.log.reason.str.replace(r"\[.*", "", regex=True))
        tab = lg.groupby(["var", "rule"]).size().unstack(fill_value=0)
        tab = tab.loc[tab.sum(axis=1).sort_values().index]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        left = np.zeros(len(tab))
        for i, c in enumerate(tab.columns):
            ax.barh(tab.index, tab[c], left=left, color=SERIES[i], height=0.6, label=c,
                    edgecolor=SURFACE, linewidth=1)
            left += tab[c].to_numpy()
        for yi, tot in enumerate(tab.sum(axis=1)):
            ax.annotate(str(int(tot)), (tot, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT2)
        ax.set_xlabel("values set to missing (out of ~360k per variable)")
        ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
        ax.set_title("Cleaning: sentinel garbage (e.g. tmax=621207, wind=1000 mph) and impossible temperature triplets",
                     loc="left", fontsize=10)
        fig.tight_layout(); savefig(fig, "report_cleaning")

    # ---- 2. EDA -------------------------------------------------------------------------------
    def seasonal_cycle(self):
        w, C = self.wide, self.clim.predict(self.wide.index)
        doy, idx = w.index.day_of_year, w.index[:365]
        fig, axes = plt.subplots(3, 5, figsize=(14, 7.2), sharex=True, sharey=True)
        for ax, s in zip(axes.flat, sorted(T, key=lambda s: -w[(s, "tmean")].std())):
            for v in ("tmax", "tmin"):
                ax.scatter(doy, w[(s, v)], s=1, color=MUTED, alpha=0.25, linewidths=0)
            ax.plot(idx.day_of_year, C.loc[idx, (s, "tmax")], color=SERIES[1], label="tmax climatology")
            ax.plot(idx.day_of_year, C.loc[idx, (s, "tmin")], color=SERIES[0], label="tmin climatology")
            ax.set_title(s, loc="left")
        axes[0, 0].legend(loc="lower center")
        for ax in axes[-1]: ax.set_xlabel("day of year")
        for ax in axes[:, 0]: ax.set_ylabel("°F")
        _suptitle(fig, "A 3-harmonic regression captures the seasonal cycle; we model the anomaly around it")
        fig.tight_layout(); savefig(fig, "report_seasonal_cycle")

    def error_budget(self):
        A = self.anom
        av = pd.DataFrame({v: A.xs(v, axis=1, level="var")[T].var() for v in config.TARGETS})
        av = av.loc[av.mean(axis=1).sort_values(ascending=False).index]
        sd = A.xs("tmean", axis=1, level="var")[T].groupby(A.index.month).std().T.loc[av.index]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})
        y = np.arange(len(av))
        for i, v in enumerate(config.TARGETS):
            axes[0].barh(y + (i - 1) * 0.27, av[v], height=0.25, color=SERIES[i], label=v)
        axes[0].set_yticks(y, av.index); axes[0].invert_yaxis(); axes[0].grid(axis="y", visible=False)
        axes[0].set_xlabel("anomaly variance = MSE of predicting climatology (°F²)"); axes[0].legend(loc="lower right")
        axes[0].set_title("Continental airports dominate the error budget", loc="left")
        heatmap(axes[1], sd, fmt="{:.1f}", cbar_label="SD of tmean anomaly (°F)")
        axes[1].set_xticks(range(12), MONTHS)
        axes[1].set_title("…and winter anomalies are ~2× summer's", loc="left")
        fig.tight_layout(); savefig(fig, "report_error_budget")

    def persistence(self):
        A = self.anom
        acf = pd.DataFrame({l: [A[(s, "tmean")].autocorr(l) for s in T] for l in range(1, 11)}, index=T)
        acf = acf.loc[acf[1].sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(8, 5))
        heatmap(ax, acf, fmt="{:.2f}", vmin=0, vmax=1, cbar_label="autocorrelation of tmean anomaly")
        ax.set_xlabel("lag (days)")
        ax.set_title("Anomalies decay fast: persistence alone can't carry days 3–5", loc="left")
        fig.tight_layout(); savefig(fig, "report_acf")

    def upstream(self):
        fig, axes = plt.subplots(3, 3, figsize=(14, 10))
        for r, tgt in enumerate(["DTW", "DEN", "BOS"]):
            for c, h in enumerate([1, 2, 4]):
                station_map(axes[r, c], self._lead_corr(tgt, h), title=f"{tgt}: corr(station today, {tgt} +{h}d)",
                              vmin=-0.8, vmax=0.8, highlight=tgt)
        _suptitle(fig, "Tomorrow's anomaly is upstream today, and the source moves further west with horizon")
        fig.tight_layout(); savefig(fig, "report_upstream_maps")

    def drivers(self):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, sv, lab in zip(axes, ["pmean", "dpmean", "v"], ["pressure", "dewpoint", "southerly wind"]):
            station_map(ax, self._lead_corr("DTW", 1, src_var=sv), title=f"{lab} today → DTW tmean tomorrow",
                          vmin=-0.6, vmax=0.6, highlight="DTW")
        _suptitle(fig, "Not just temperature: a W-low/E-high pressure dipole, moist air and southerly flow all mean warmer")
        fig.tight_layout(); savefig(fig, "report_dtw_drivers")

    # ---- 3. baselines + OLS -> ridge ------------------------------------------------------------
    def baselines(self):
        names = {"climatology": "climatology", "persistence": "persistence (tomorrow = today)",
                 "damped_anomaly": "damped anomaly (1-covariate OLS)"}
        res = {v: cached_backtest(f"{k}_all", None, self.wide) for k, v in names.items()}
        res["final model"] = cached_backtest("final_all", models.final_model, self.wide, eval_origins="all", verbose=False)
        tab = compare({k: d[d.test_year.isin(EVAL_YEARS)] for k, d in res.items()}, by=["horizon"])
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        style = {"climatology": dict(color=MUTED, ls="--", marker=None)}
        for i, c in enumerate(tab.columns):
            kw = style.get(c, dict(marker="o", color=[None, SERIES[3], SERIES[2], C_FINAL][i]))
            ax.plot(tab.index, tab[c], label=c, **kw)
        ax.set_xticks(config.HORIZONS); ax.set_xlabel("horizon (days)"); ax.set_ylabel("MSE (°F²)")
        ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
        ax.set_title("Baselines vs the final model (2010–14 folds)", loc="left")
        fig.tight_layout(); savefig(fig, "report_baselines")

    def ols_to_ridge(self):
        Xs = make_features(self.anom, train_origins(self.wide, None), FeatureSpec()).to_numpy()
        Xs = (Xs - Xs.mean(0)) / np.where(Xs.std(0) == 0, 1, Xs.std(0))
        sv2 = np.linalg.svd(Xs, compute_uv=False) ** 2
        edf = lambda a: float(np.sum(sv2 / (sv2 + a)))
        path = mse_table("path_ridge_full")
        ev = path[path.split == "eval"].pivot(index="alpha", columns="horizon", values="mse")
        own = mse_table("path_local_own")
        own_ols = own[(own.split == "eval") & (own.alpha == own.alpha.min())].set_index("horizon")["mse"]
        _, best = tuned("path_ridge_full")
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
        x = np.array([edf(a) for a in ev.index])
        for h in (1, 3, 5):
            axes[0].plot(x, ev[h], marker="o", color=HZ_COLORS[h], label=f"h={h}")
            axes[0].scatter([edf(best[h])], [ev.loc[best[h], h]], s=130, facecolors="none", edgecolors=TEXT, zorder=5)
        axes[0].set_xscale("log"); axes[0].set_yscale("log")
        axes[0].set_xlabel("effective degrees of freedom of ridge (log)"); axes[0].set_ylabel("MSE (°F², log)")
        axes[0].annotate("OLS", (x[0], ev.iloc[0][1]), xytext=(-28, 0), textcoords="offset points", va="center",
                         fontsize=9, color=TEXT2)
        axes[0].legend(loc="upper center")
        axes[0].set_title("Ridge path: 2,227 features, ~3,300 days (○ = λ tuned on 2005–09)", loc="left")
        comp = {"OLS, own airport only (36 features)": own_ols, "OLS, all 2,227 features": ev.iloc[0],
                "ridge, all features": pd.Series({h: ev.loc[best[h], h] for h in config.HORIZONS})}
        for (k, s), c in zip(comp.items(), [SERIES[1], SERIES[7], SERIES[6]]):
            axes[1].plot(s.index, s.values, marker="o", color=c, label=k)
        axes[1].set_yscale("log"); axes[1].set_xticks(config.HORIZONS); axes[1].set_xlabel("horizon (days)")
        axes[1].set_ylabel("MSE (°F², log)"); axes[1].legend(loc="upper left")
        axes[1].set_title("OLS on the full field overfits; regularization makes it the best", loc="left")
        fig.tight_layout(); savefig(fig, "report_ols_to_ridge")
        return pd.DataFrame({"lambda": best, "EDF": {h: round(edf(a)) for h, a in best.items()}}).T

    def coef_maps(self):
        _, best = tuned("path_ridge_full")
        full = models.RidgeForecaster(alpha=best).fit(self.wide, train_origins(self.wide, None))
        coef = full.coef_frame()
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, h in zip(axes, (1, 3, 5)):
            c = coef[("DTW", "tmean", h)].abs()
            c = c[~c.index.str.startswith(("cos", "sin"))]
            st = c.groupby(c.index.str.split("_").str[0]).sum()
            station_map(ax, (st / st.max()).to_dict(), title=f"DTW +{h}d: Σ|coef| by station", cmap=SEQ_BLUE,
                          vmin=0, vmax=1, highlight="DTW")
        _suptitle(fig, "What ridge learned for DTW: weight moves from next door to the Plains / Pacific NW")
        fig.tight_layout(); savefig(fig, "report_dtw_coef_maps")

    # ---- 4. per-airport vs global ---------------------------------------------------------------
    LADDER = {
        "own airport only": "path_local_own",
        "+ 5 nearest stations": "path_local_knn5",
        "+ 10 nearest": "path_local_knn10",
        "+ 20 nearest": "path_local_knn20",
        "per airport, all 98 stations": "path_ridge_lags01",
        "relative features, per airport": "path_rel_local",
        "relative features, ONE pooled model": "path_rel_pooled",
        "relative features, partial pooling": "path_rel_partial_base1000",
    }

    def local_vs_global(self):
        lad = pd.DataFrame({k: tuned(v)[0] for k, v in self.LADDER.items()}).T
        lad["mean"] = lad.mean(axis=1)
        colors = [SERIES[1]] * 4 + [C_RIDGE] + [C_POOL] * 3
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharey=True)
        ypos = np.arange(len(lad))[::-1]
        for ax, h in zip(axes, [1, 3, 5, "mean"]):
            vals = lad[h]
            ax.hlines(ypos, vals.min() * 0.97, vals, color=GRID, lw=1)
            ax.scatter(vals, ypos, s=50, color=colors, zorder=3, edgecolors=SURFACE, linewidths=1)
            b = list(lad.index).index(vals.idxmin())
            ax.annotate(f"{vals.min():.1f}", (vals.min(), ypos[b]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
            ax.set_title(f"h = {h}" if h != "mean" else "mean over horizons", loc="left"); ax.set_xlabel("MSE")
        axes[0].set_yticks(ypos, lad.index)
        _suptitle(fig, "Day 1 is local, days 3+ need the whole map; sharing across airports pays only when partial")
        fig.tight_layout(); savefig(fig, "report_local_vs_global")

    def partial_pooling(self):
        pp = mse_table("path_rel_partial_base1000")
        pp = pp[pp.split == "eval"].pivot(index="alpha", columns="horizon", values="mse")
        loc_ev, _ = tuned("path_rel_local"); pool_ev, _ = tuned("path_rel_pooled")
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
        for ax, h in zip(axes, [1, 3, 5]):
            ax.plot(pp.index, pp[h], marker="o", color=C_POOL, label="partial pooling")
            ax.axhline(loc_ev[h], color=SERIES[1], lw=1.4, ls="--", label="separate model per airport")
            ax.axhline(pool_ev[h], color=SERIES[2], lw=1.4, ls=":", label="one pooled model")
            ax.set_xscale("log"); ax.set_xlabel("λ_dev: shrinkage of each airport toward the pooled fit")
            ax.set_title(f"h = {h}", loc="left")
        axes[0].set_ylabel("MSE")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
        _suptitle(fig, "Partial pooling beats both extremes; optimal shrinkage grows with horizon")
        fig.tight_layout(rect=(0, 0.07, 1, 1)); savefig(fig, "report_partial_pooling")

    # ---- 5. other variants ------------------------------------------------------------------------
    OTHERS = {
        "ridge, all lags": "path_ridge_full",
        "ridge, lags 0–1 (reference)": "path_ridge_lags01",
        "+ weighted LS by month": "path_ridge_wls",
        "+ winsorized features": "path_ridge_clip",
        "+ hinge terms max(x,0)": "path_ridge_hinge",
        "PCR": "pcr_tuned0509_all",
        "seasonally varying coefficients": "ridge_season1_tuned0509_all",
        "ridge on top-200 LightGBM-screened features*": "path_selridge_k200",
        "partial pooling": "path_rel_partial_base1000",
    }

    def variants(self):
        rows = {k: tuned(v)[0].mean() for k, v in self.OTHERS.items() if _path(v).exists()}
        s = pd.Series(rows)
        s["final: 50/50 ridge + partial pooling"] = score(self.final_all_eval())["mse"].iloc[0]
        ref = s["ridge, lags 0–1 (reference)"]
        s = s.sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        y = np.arange(len(s))
        col = [C_FINAL if "final" in k else (MUTED if v > ref else C_POOL) for k, v in s.items()]
        ax.hlines(y, ref, s.values, color=GRID, lw=1.5)
        ax.scatter(s.values, y, color=col, s=55, zorder=3, edgecolors=SURFACE, linewidths=1)
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
        for yi, v in zip(y, s.values):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXT2)
        ax.set_xlim(s.min() - 0.25, s.max() + 0.2); ax.set_ylim(-0.6, len(s) - 0.2)
        ax.set_yticks(y, s.index); ax.grid(axis="y", visible=False)
        ax.set_xlabel("MSE, 2010–14 folds (mean over horizons)")
        ax.set_title("Regression variants vs plain ridge   (*screening used 2005–09; not shipped)", loc="left", fontsize=10)
        fig.tight_layout(); savefig(fig, "report_variants")

    # ---- 6. final model ---------------------------------------------------------------------------
    def final_all_eval(self):
        d = cached_backtest("final_all", models.final_model, self.wide, eval_origins="all", verbose=False)
        return d[d.test_year.isin(EVAL_YEARS)]

    def blend_weight(self):
        key = ["origin", "station", "var", "horizon", "test_year", "y"]
        ra = preds_at("path_ridge_lags01", tuned("path_ridge_lags01")[1], columns=key + ["pred"])
        pa = preds_at("path_rel_partial_base1000", tuned("path_rel_partial_base1000")[1], columns=key + ["pred"])
        M = ra.merge(pa, on=key, suffixes=("_r", "_p"))
        ws = np.linspace(0, 1, 11)
        wt = pd.DataFrame({lab: [((w * M.pred_r + (1 - w) * M.pred_p - M.y) ** 2)[M.test_year.isin(yrs)].mean() for w in ws]
                           for lab, yrs in (("tune folds 2005–09", SELECTION_YEARS), ("report folds 2010–14", EVAL_YEARS))},
                          index=ws)
        ev = M[M.test_year.isin(EVAL_YEARS)].assign(final=lambda d: 0.5 * d.pred_r + 0.5 * d.pred_p)
        yr = pd.DataFrame({m: ((ev[c] - ev.y) ** 2).groupby(ev.test_year).mean()
                           for m, c in (("per-airport ridge", "pred_r"), ("partial pooling", "pred_p"), ("final 50/50", "final"))})
        fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
        for i, c in enumerate(wt.columns):
            axes[0].plot(wt.index, wt[c], marker="o", color=[MUTED, C_FINAL][i], label=c)
        axes[0].axvline(0.5, color=MUTED, lw=1, ls="--")
        axes[0].set_xlabel("weight on per-airport ridge (rest on partial pooling)"); axes[0].set_ylabel("MSE")
        axes[0].legend(loc="upper center"); axes[0].set_title("Averaging the two designs beats either alone", loc="left")
        for i, c in enumerate(yr.columns):
            axes[1].plot(yr.index, yr[c], marker="o", color=[C_RIDGE, C_POOL, C_FINAL][i], label=c)
        axes[1].set_xticks(yr.index); axes[1].set_xlabel("held-out year"); axes[1].set_ylabel("MSE")
        axes[1].legend(loc="upper left"); axes[1].set_title("…in every held-out year", loc="left")
        fig.tight_layout(); savefig(fig, "report_blend")

    def expected_mse(self):
        refs = {"climatology": cached_backtest("climatology_protocol", None, self.wide),
                "damped anomaly": cached_backtest("damped_anomaly_protocol", None, self.wide),
                "final model": self.final_protocol}
        by_year = compare(refs, by=["test_year"])
        return pd.DataFrame({"protocol MSE (mean of 10 LOYO years)": by_year.mean(),
                             "SD across years": by_year.std(), "best year": by_year.min(),
                             "worst year": by_year.max()}).round(2)

    def final_breakdown(self):
        fin = self.final_protocol
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [0.9, 1.1, 1.5]})
        hz = score(fin, by=["horizon", "var"])["mse"].unstack("var")
        for i, v in enumerate(config.TARGETS):
            axes[0].plot(hz.index, hz[v], marker="o", color=SERIES[i], label=v)
        axes[0].set_xticks(config.HORIZONS); axes[0].set_xlabel("horizon (days)"); axes[0].set_ylabel("MSE (°F²)")
        axes[0].legend(loc="upper left"); axes[0].set_title("By horizon: tmax hardest", loc="left")
        sv = score(fin, by=["station", "var"])["mse"].unstack("var")
        sv = sv.loc[sv.mean(axis=1).sort_values(ascending=False).index]
        heatmap(axes[1], sv, fmt="{:.0f}", cbar_label="MSE (°F²)")
        axes[1].set_title("By airport: DEN, DLH, TVC worst; coastal best", loc="left")
        mh = score(fin.assign(month=fin.origin.dt.month), by=["month", "horizon"])["mse"].unstack("month")
        heatmap(axes[2], mh, fmt="{:.0f}", cbar_label="MSE (°F²)")
        axes[2].set_xticks(range(12), MONTHS); axes[2].set_ylabel("horizon")
        axes[2].set_title("By month: winter, days 3–5", loc="left")
        _suptitle(fig, "Final model, protocol backtest (10 held-out years × 12 months)")
        fig.tight_layout(); savefig(fig, "report_final_breakdown")

    # ---- 7. how good is it: baselines, operational forecasts, surrogate Bayes floor ------------------
    def _eval_mse(self, name):
        d = cached_backtest(name, None, self.wide)
        return score(d[d.test_year.isin(EVAL_YEARS)], by=["horizon"])["mse"]

    def benchmarks(self):
        from .evaluate import NWS_MSE, linear_floor
        fl = linear_floor()
        lc = fl["learning"].pivot(index="years", columns="horizon", values="mse")
        tab = pd.DataFrame({
            "climatology": self._eval_mse("climatology_all"),
            "ridge trained on 1 year": lc.loc[1],
            "final model": self._eval_mse("final_all"),
            "ridge trained on 9 years": lc.loc[9],
            "linear floor, unlimited data (Gaussian surrogate)": fl["gaussian"].query("alpha < 1").set_index("horizon")["mse"],
            "NWS operational, ~2006 (approx.)": pd.Series(NWS_MSE),
        }).T
        tab["mean"] = tab.mean(axis=1)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        sty = {"climatology": dict(color=MUTED, ls="--", marker=None),
               "ridge trained on 1 year": dict(color=SERIES[1], marker="o", alpha=0.6),
               "final model": dict(color=C_FINAL, marker="o", lw=2.6),
               "ridge trained on 9 years": dict(color=C_RIDGE, marker="o", alpha=0.6),
               "linear floor, unlimited data (Gaussian surrogate)": dict(color=TEXT, ls=":", marker="s"),
               "NWS operational, ~2006 (approx.)": dict(color=SERIES[2], ls="-.", marker="^")}
        for k, row in tab.drop(columns="mean").iterrows():
            ax.plot(row.index, row.values, label=k, **sty[k])
        ax.set_xticks(config.HORIZONS); ax.set_xlabel("horizon (days)"); ax.set_ylabel("MSE (°F²)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.set_title("Even an optimistic linear floor sits above operational forecasts (2010–14 folds, every origin)", loc="left")
        fig.tight_layout(); savefig(fig, "report_benchmarks")
        clim, fin, floor = tab.loc["climatology", "mean"], tab.loc["final model", "mean"], \
            tab.loc["linear floor, unlimited data (Gaussian surrogate)", "mean"]
        print(f"share of the climatology -> floor gap closed: {(clim - fin) / (clim - floor):.0%}")
        return tab.round(1)

    # ---- 8. diagnostics -------------------------------------------------------------------------------
    def diagnostics(self):
        from .evaluate import diagnostics
        D = diagnostics()
        cv = D["alpha_cv"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharex=True)
        for ax, h in zip(axes, (1, 3, 5)):
            c = cv[cv.horizon == h].set_index("alpha")
            ax.plot(c.index, c.loo, marker="o", color=SERIES[1], label="leave-one-out (PRESS) estimate")
            ax.plot(c.index, c.loyo, marker="o", color=C_FINAL, label="actual error on held-out years")
            for col, colr in (("loo", SERIES[1]), ("loyo", C_FINAL)):
                a = c[col].idxmin()
                ax.scatter([a], [c.loc[a, col]], s=140, facecolors="none", edgecolors=colr, zorder=5)
            ax.set_xscale("log"); ax.set_xlabel("ridge λ"); ax.set_title(f"h = {h}", loc="left")
        axes[0].set_ylabel("MSE (°F²)"); axes[0].legend(loc="upper right")
        _suptitle(fig, "iid leave-one-out under-shrinks and is optimistic: overlapping days leak; tune on whole years")
        fig.tight_layout(); savefig(fig, "report_loo_vs_loyo")
        return D

    # ---- 9. features tried after the main study --------------------------------------------------------
    def feature_trials(self):
        from .evaluate import feature_trials
        F = feature_trials()
        tab = F["by_horizon"].pivot(index="variant", columns="horizon", values="mse")
        tab["mean"] = tab.mean(axis=1)
        tab["Δ vs base"] = tab["mean"] - tab.loc["base ridge", "mean"]
        yr = F["by_year"].pivot(index="variant", columns="test_year", values="mse")
        yr = (yr - yr.loc["base ridge"]).drop(index="base ridge")
        return tab.round(2), yr.round(3)
