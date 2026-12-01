"""Project-wide constants: paths, station lists, variable names, protocol settings."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # project root (this package lives in archive/wx/)
RAW_RDA = ROOT / "weather.rda"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FIG_DIR = ROOT / "figures"

# --- stations ---------------------------------------------------------------
ALL_STATIONS = """ABQ AIY ALB AMA ATL AUS BFL BHM BIS BMG BNA BOS BTR BUF BWI BZN CHA CHS
CLE CLL CLT CMI COS CRW CVG DEN DFW DLH DSM DTW EKO ELP EUG EYW FAR FLG FLL FNT FOE FSD
GEG GJT GNV GRB GRR HFD HOU IAD ILG IND LAN LAS LAX LCK LGA LIT LNK MAF MCI MCO MEM MIA
MKE MOB MOT MSN MSP MYR OAK OKC OLM OMA ORD PDX PHL PHX PIT PVD RAP RDU RFD RIC RNO SAN
SAT SAV SDF SEA SFO SLC STL SUX TLH TTN TUL TUS TVC UNV""".split()

TARGET_STATIONS = ["ABQ", "ATL", "BOS", "DEN", "DFW", "DLH", "DTW", "EYW",
                   "IAD", "LAN", "LAX", "SEA", "SFO", "SLC", "TVC"]

# (lat, lon) from py/stations.csv, which archive/make_stations.py builds from OurAirports
with open(ROOT / "py" / "stations.csv", newline="") as _f:
    STATION_COORDS = {r["station"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(_f)}

# --- variables --------------------------------------------------------------
# raw column suffix -> short name used everywhere in Python
RAW_TO_SHORT = {
    "Max.TemperatureF": "tmax", "Mean.TemperatureF": "tmean", "Min.TemperatureF": "tmin",
    "Max.Dew.PointF": "dpmax", "MeanDew.PointF": "dpmean", "Min.DewpointF": "dpmin",
    "Max.Humidity": "hmax", "Mean.Humidity": "hmean", "Min.Humidity": "hmin",
    "Max.Sea.Level.PressureIn": "pmax", "Mean.Sea.Level.PressureIn": "pmean",
    "Min.Sea.Level.PressureIn": "pmin",
    "Max.VisibilityMiles": "vismax", "Mean.VisibilityMiles": "vismean", "Min.VisibilityMiles": "vismin",
    "Max.Wind.SpeedMPH": "wmax", "Mean.Wind.SpeedMPH": "wmean", "Max.Gust.SpeedMPH": "gust",
    "PrecipitationIn": "precip", "CloudCover": "cloud", "Events": "events", "WindDirDegrees": "wdir",
}
SHORT_TO_RAW = {v: k for k, v in RAW_TO_SHORT.items()}

TARGETS = ["tmax", "tmean", "tmin"]
HORIZONS = [1, 2, 3, 4, 5]

# --- evaluation protocol ----------------------------------------------------
# Validation year: for each month we see days 1..15 and predict days 16..20.
ORIGIN_DAY = 15
HISTORY_DAYS = 15          # max look-back available at forecast time (days 1..15)
TRAIN_YEARS = list(range(2005, 2015))
