from dataclasses import dataclass
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
STATIONS_CSV = PY_DIR / "stations.csv"

TARGET_STATIONS = ["ABQ", "ATL", "BOS", "DEN", "DFW", "DLH", "DTW", "EYW",
                   "IAD", "LAN", "LAX", "SEA", "SFO", "SLC", "TVC"]
TARGETS = ["tmax", "tmean", "tmin"]
HORIZONS = list(range(1, 6))

# each month we see days 1-15 and forecast days 16-20 from the 15th
ORIGIN_DAY = 15
HISTORY_DAYS = 15

FIELD_VARS = ["tmax", "tmin", "dpmean", "pmean", "u", "v", "cloud", "hmean", "precip"]
ROLL_VARS = ["tmean", "pmean", "dpmean"]        # also used as 15-day averages


@dataclass(frozen=True)
class Params:
    """Tuned on backtest years 2005-09 (archive/FINDINGS.md)."""
    harmonics: int = 3
    national_alphas: tuple = (3000, 3000, 10000, 10000, 30000)
    pooled_alpha: int = 1000
    pooled_dev_alphas: tuple = (300, 1000, 3000, 10000, 30000)
    blend: float = 0.5  # weighting for the two models
