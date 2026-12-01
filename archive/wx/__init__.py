"""wx: the Python side of the STAT 600 capstone (EDA, experiments, charts). The shipped model is in r/.

    data      load + clean weather.rda, seasonal climatology
    models    features and every forecaster; final_model()
    evaluate  leave-one-year-out backtests, experiment registry, post-hoc analyses
    report    charts/tables used by analysis.ipynb (imported lazily: needs matplotlib)
"""
from . import config, data, evaluate, models  # noqa: F401
from .data import load_weather  # noqa: F401
