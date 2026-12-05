"""Download the real-data sources used to fill three 1970s gaps in county_decade_X.

1. NHGIS extract #3
   - 1970 Count 1, county: NT1 (all persons) + NT3 (persons in rural areas).
     Time series D15 has no 1970 row for Adams County WI (55001); urban = NT1 - NT3.
     NT1/NT3 for all counties are also used to check that this reproduces D15 1970.
   - 1970 Count 2, STATE level: NT35A (persons per room), NT46A (value), NT50A (plumbing).
     The Count 2 county file has no District of Columbia row; DC is a state-level unit,
     so its state row equals county 11001.
2. Adams WI turned out to be absent from the Count 1 county file as well, and from every
   Count 1 sub-county level (extract #4: enumeration districts and county-subdivision-
   place parts, Wisconsin). Extract #5: Count 1 whole-place totals, Wisconsin (Adams city,
   Friendship, Wisconsin Dells). Extract #6: Count 1 NT1 + NT3 at STATE level, so that
   Wisconsin minus its 71 listed counties gives Adams' total and urban population.
3. Census Bureau Table S1, median household income by state 1969-1999 (current and
   1999 dollars). Same producer and method as Table C1 (county), which omits DC.

Output (raw, untouched): ml_meta/data/raw/nhgis/extract{3,4,5,6}_definition.json,
    nhgis<NNNN>_csv.zip; ml_meta/data/raw/census_hist_income/state1_median_hh_income_1969_1999.csv
Usage:  python3 -I 11_download_fill_sources.py s1 extract3 extract4 extract5 extract6
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://api.ipums.org"
PARAMS = {"collection": "nhgis", "version": 2}
RAW = Path("/path/to/research/ml_meta/data/raw")
S1_URL = ("https://www2.census.gov/programs-surveys/decennial/tables/time-series/"
          "historical-income-states/state1.csv")


def api_key():
    key = os.environ.get("IPUMS_API_KEY")
    if not key:
        key = Path("~/.config/ipums/api_key").expanduser().read_text().strip()
    return key


HEADERS = {"Authorization": api_key()}


def get_json(url):
    r = requests.get(url, params=PARAMS, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r.json()


def download_s1():
    dest = RAW / "census_hist_income" / "state1_median_hh_income_1969_1999.csv"
    r = requests.get(S1_URL, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"Downloaded Census Table S1: {dest} ({len(r.content)} bytes)", flush=True)


EXTRACTS = {
    # extract #3
    "extract3": {
        "datasets": {
            "1970_Cnt1": {"dataTables": ["NT1", "NT3"], "geogLevels": ["county"]},
            "1970_Cnt2": {"dataTables": ["NT35A", "NT46A", "NT50A"], "geogLevels": ["state"]},
        },
        "dataFormat": "csv_header",
        "description": "ml_meta 1970 gap fills: Count 1 urban/rural (county), Count 2 housing (state, for DC)",
    },
    # extract #4: extract #3 showed Adams WI is absent from the 1970 Count 1 COUNTY file
    # too, so take Count 1 below county level (Wisconsin only) and sum Adams' records.
    "extract4": {
        "datasets": {
            "1970_Cnt1": {"dataTables": ["NT1", "NT3"], "geogLevels": ["enumdist_061", "place_070"]},
        },
        "geographicExtents": ["550"],
        "dataFormat": "csv_header",
        "description": "ml_meta Adams WI 1970 urban/rural: Count 1 enumeration districts + place parts, Wisconsin",
    },
    # extract #5: Adams WI is missing at every Count 1 sub-county level as well, so take
    # whole-place totals (State--Place) to check that no place in Adams reached 2,500.
    "extract5": {
        "datasets": {"1970_Cnt1": {"dataTables": ["NT1", "NT3"], "geogLevels": ["place"]}},
        "geographicExtents": ["550"],
        "dataFormat": "csv_header",
        "description": "ml_meta Adams WI 1970: Count 1 place totals, Wisconsin",
    },
    # extract #6: state totals, so that state minus listed counties isolates Adams WI
    "extract6": {
        "datasets": {"1970_Cnt1": {"dataTables": ["NT1", "NT3"], "geogLevels": ["state"]}},
        "dataFormat": "csv_header",
        "description": "ml_meta 1970 Count 1 urban/rural, state level",
    },
}


def nhgis_extract(tag):
    out = RAW / "nhgis"
    definition = EXTRACTS[tag]
    (out / f"{tag}_definition.json").write_text(json.dumps(definition, indent=2))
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
        time.sleep(20)
    (out / f"extract_{number}_status.json").write_text(json.dumps(info, indent=2))
    for name, link in info["downloadLinks"].items():
        dest = out / Path(link["url"]).name
        with requests.get(link["url"], headers=HEADERS, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        print(f"Downloaded {name}: {dest} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    # run 2026-11-12 as: s1 extract3, then extract4, then extract5, then extract6
    for step in sys.argv[1:]:
        if step == "s1":
            download_s1()
        elif step in EXTRACTS:
            nhgis_extract(step)
        else:
            sys.exit(f"unknown step {step}; use s1, extract3, extract4, extract5, extract6")
