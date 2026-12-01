"""How py/stations.csv (airport coordinates) was made: looked up in OurAirports, a public-domain airport database.

    python archive/make_stations.py        # from the project root

Source: https://ourairports.com/data/ (airports.csv). Each station code is matched to the US airport with ICAO
ident "K" + code. AIY (Atlantic City Bader Field, closed 2006) is not listed as KAIY, so it is matched by its
OurAirports id. Writes py/stations.csv and the identical copy used by the R version, r/stations.csv.
"""
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))
import data  # noqa: E402
from config import TARGET_STATIONS  # noqa: E402

URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
SPECIAL = {"AIY": "US-11513"}
OUTPUTS = [ROOT / "py" / "stations.csv", ROOT / "archive" / "r" / "stations.csv"]


def main():
    with urllib.request.urlopen(URL) as r:
        oa = pd.read_csv(io.BytesIO(r.read()), keep_default_na=False, low_memory=False).set_index("ident")
    stations = data.to_weather(data.read_raw(ROOT / "weather.rda"))["tmax"].columns
    rows = []
    for s in stations:
        rec = oa.loc[SPECIAL.get(s, "K" + s)]
        rows.append(dict(station=s, lat=round(float(rec.latitude_deg), 4), lon=round(float(rec.longitude_deg), 4),
                         is_target=s in TARGET_STATIONS, ident=rec.name, name=rec["name"]))
    for out in OUTPUTS:
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {len(rows)} stations to {out}")


if __name__ == "__main__":
    main()
