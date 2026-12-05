"""Submit and download NHGIS extract #2: county boundary files + urban/rural population.

Purpose
    1. Historical county boundaries for every source vintage used in the covariate
       panel, so each source county can be assigned to a mortality "consistent
       county" by area overlay (05b_build_crosswalk.R).
    2. Time series table D15 (persons by urban / rural status), county, 1970-2010,
       for the urbanization column.

Boundary files (NHGIS names):
    us_county_1970_tl2008, us_county_1980_tl2008, us_county_1990_tl2008,
    us_county_2000_tl2010, us_county_2010_tl2010, us_county_2012_tl2012 (ACS 2008-12),
    us_county_2019_tl2019 (ACS 2015-19)

Output (raw, untouched): ml_meta/data/raw/nhgis/extract2_definition.json,
    nhgis<NNNN>_shape.zip, nhgis<NNNN>_csv.zip
Usage:  python3 -I 05_download_nhgis_extract2.py
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.ipums.org"
PARAMS = {"collection": "nhgis", "version": 2}
OUT_DIR = Path("/path/to/research/ml_meta/data/raw/nhgis")


def api_key():
    key = os.environ.get("IPUMS_API_KEY")
    if not key:
        key = Path("~/.config/ipums/api_key").expanduser().read_text().strip()
    return key


HEADERS = {"Authorization": api_key()}
SHAPEFILES = [
    "us_county_1970_tl2008", "us_county_1980_tl2008", "us_county_1990_tl2008",
    "us_county_2000_tl2010", "us_county_2010_tl2010", "us_county_2012_tl2012",
    "us_county_2019_tl2019",
]
URBAN_YEARS = {"1970", "1980", "1990", "2000", "2010"}


def get_json(url):
    r = requests.get(url, params=PARAMS, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r.json()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = get_json(f"{API}/metadata/time_series_tables/D15")
    years = [y["description"] for y in meta["years"] if y["description"] in URBAN_YEARS]
    if len(years) != len(URBAN_YEARS):
        sys.exit(f"D15 years found: {years}")
    definition = {
        "timeSeriesTables": {"D15": {"geogLevels": ["county"], "years": years}},
        "timeSeriesTableLayout": "time_by_row_layout",
        "shapefiles": SHAPEFILES,
        "dataFormat": "csv_header",
        "description": "ml_meta county boundaries 1970-2019 + urban/rural 1970-2010",
    }
    (OUT_DIR / "extract2_definition.json").write_text(json.dumps(definition, indent=2))

    r = requests.post(f"{API}/extracts", params=PARAMS, headers=HEADERS, json=definition, timeout=120)
    if r.status_code >= 300:
        sys.exit(f"Submit failed {r.status_code}: {r.text[:2000]}")
    number = r.json()["number"]
    print(f"Submitted NHGIS extract #{number}", flush=True)

    while True:
        info = get_json(f"{API}/extracts/{number}")
        print(time.strftime("%H:%M:%S"), "status:", info["status"], flush=True)
        if info["status"] == "completed":
            break
        if info["status"] in ("failed", "canceled"):
            sys.exit(f"Extract {number} ended with status {info['status']}: {info}")
        time.sleep(30)

    (OUT_DIR / f"extract_{number}_status.json").write_text(json.dumps(info, indent=2))
    for name, link in info["downloadLinks"].items():
        dest = OUT_DIR / Path(link["url"]).name
        with requests.get(link["url"], headers=HEADERS, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        print(f"Downloaded {name}: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
