"""Submit and download one NHGIS county-level extract for the ml_meta covariate panel.

Scope: U.S. counties, decennial censuses 1970-2010 plus ACS 5-year 2008-2012
(primary 2010s) and 2015-2019 (backup). Full-population covariates.

Output (raw, untouched NHGIS files):
    ml_meta/data/raw/nhgis/extract_definition.json
    ml_meta/data/raw/nhgis/nhgis<NNNN>_csv.zip  (+ codebooks inside)

API key is read from env IPUMS_API_KEY or ~/.config/ipums/api_key.
Usage:  python3 -I 01_download_nhgis.py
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
COUNTY = ["county"]


def api_key():
    key = os.environ.get("IPUMS_API_KEY")
    if not key:
        key = Path("~/.config/ipums/api_key").expanduser().read_text().strip()
    return key


HEADERS = {"Authorization": api_key()}

# ---------------------------------------------------------------- source tables
# Each table was checked against NHGIS metadata (variables + universe) before use.
DATASETS = {
    "1970_Cnt2": [
        "NT35A",   # persons per room (100%)
        "NT46A",   # value of owner-occupied units (distribution; median computed later)
        "NT50A",   # plumbing facilities, year-round units
    ],
    "1970_Cnt4H": [
        "NT18A",   # air conditioning, year-round units
        "NT18B",   # air conditioning, occupied units
        "NT25A",   # house heating fuel, occupied units
        "NT8A",    # year structure built (has '1939 or earlier')
        "NT9A",    # units in structure (has 'mobile home or trailer')
        "NT129A",  # income by gross rent as % of income
        "NT17A",   # automobiles available
    ],
    "1970_Cnt4Pb": [
        "NT62A",   # industry, employed 16+ (agriculture and mining separate)
    ],
    "1980_STF1": [
        "NT37A",   # persons per room
        "NT39",    # median value
        "NT47A",   # plumbing facilities
    ],
    "1980_STF3": [
        "NT65",    # industry (agriculture combined with mining)
        "NT120",   # air conditioning
        "NT112",   # house heating fuel
        "NT109A",  # year structure built
        "NT102A",  # units in structure
        "NT132",   # household income by gross rent as % of income
        "NT121A",  # occupied units with no vehicle available
        "NT69",    # median household income in 1979
    ],
    "1990_STF1": [
        "NH21",    # persons per room
        "NH23B",   # median value
    ],
    "1990_STF3": [
        "NP77",    # industry
        "NH30",    # house heating fuel
        "NH25",    # year structure built
        "NH20",    # units in structure
        "NH61A",   # median value
        "NH50",    # household income by gross rent as % of income
        "NH37",    # tenure by vehicles available
        "NH64",    # plumbing facilities
        "NP80A",   # median household income in 1989
    ],
    "2000_SF3a": [
        "NP049C",  # sex by industry (agriculture combined with mining)
        "NP051D",  # sex by detailed agriculture / mining industry
        "NH040A",  # house heating fuel
        "NH034A",  # year structure built
        "NH030A",  # units in structure
        "NH076A",  # median value, specified owner-occupied
        "NH069A",  # gross rent as % of household income
        "NH044A",  # tenure by vehicles available
        "NH047A",  # plumbing facilities
        "NH020A",  # tenure by occupants per room
        "NP053A",  # median household income in 1999
    ],
}
ACS_TABLES = [
    "C24030",  # sex by industry
    "B25040",  # house heating fuel
    "B25034",  # year structure built
    "B25024",  # units in structure
    "B25077",  # median value
    "B25070",  # gross rent as % of household income
    "B25044",  # tenure by vehicles available
    "B25047",  # plumbing facilities
    "B25014",  # tenure by occupants per room
    "B19013",  # median household income
    "B09020",  # 65+ relationship by household type incl. living alone
]
for acs in ["2008_2012_ACS5a", "2015_2019_ACS5a"]:
    DATASETS[acs] = ACS_TABLES

# ---------------------------------------------------------- time series tables
TIME_SERIES = [
    "AV0",  # total population
    "B18",  # persons by race [5]
    "A35",  # persons of Hispanic or Latino origin
    "AE7",  # Hispanic origin by race (1980+)
    "B57",  # persons by age [18]  (65+ total)
    "CV5",  # occupied housing units by household size (1-person households)
    "AR5",  # total households
    "B14",  # persons in households / group quarters
    "B04",  # 65+ in households by household type by relationship (living-alone proxy)
    "CR1",  # 65+ in households
    "AH4",  # group quarters by age by type (65+ institutionalized)
    "BX3",  # 25+ by sex by educational attainment [6]
    "B84",  # 16+ by labor force and employment status
    "C98",  # aggregate travel time to work
    "CW0",  # total commuters
    "CL6",  # persons below poverty level
    "AX6",  # persons for whom poverty status is determined
    "B37",  # occupied housing units by tenure
    "B79",  # median household income (1980+), cross-check
]
WANTED_YEARS = {"1970", "1980", "1990", "2000", "2010", "2008-2012", "2015-2019"}  # matched on year description


def get_json(url):
    r = requests.get(url, params=PARAMS, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r.json()


def build_definition():
    datasets = {}
    for ds, tables in DATASETS.items():
        meta = get_json(f"{API}/metadata/datasets/{ds}")
        available = {t["name"] for t in meta["dataTables"]}
        missing = [t for t in tables if t not in available]
        if missing:
            sys.exit(f"Tables not found in {ds}: {missing}")
        if "county" not in {g["name"] for g in meta["geogLevels"]}:
            sys.exit(f"{ds} has no county level")
        datasets[ds] = {"dataTables": tables, "geogLevels": COUNTY}

    tst = {}
    for code in TIME_SERIES:
        meta = get_json(f"{API}/metadata/time_series_tables/{code}")
        years = [y["description"] for y in meta["years"] if y["description"] in WANTED_YEARS]
        if "county" not in {g["name"] for g in meta["geogLevels"]}:
            sys.exit(f"{code} has no county level")
        tst[code] = {"geogLevels": COUNTY, "years": years}
        print(f"  {code}: {meta['description'][:60]} -> years {years}")

    return {
        "datasets": datasets,
        "timeSeriesTables": tst,
        "timeSeriesTableLayout": "time_by_row_layout",
        "dataFormat": "csv_header",
        "breakdownAndDataTypeLayout": "single_file",
        "description": "ml_meta county covariates 1970-2010 + ACS 2008-2012/2015-2019",
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Building extract definition from NHGIS metadata ...")
    definition = build_definition()
    (OUT_DIR / "extract_definition.json").write_text(json.dumps(definition, indent=2))

    r = requests.post(f"{API}/extracts", params=PARAMS, headers=HEADERS, json=definition, timeout=120)
    if r.status_code >= 300:
        sys.exit(f"Submit failed {r.status_code}: {r.text[:2000]}")
    number = r.json()["number"]
    print(f"Submitted NHGIS extract #{number}")

    status_url = f"{API}/extracts/{number}"
    while True:
        info = get_json(status_url)
        status = info["status"]
        print(time.strftime("%H:%M:%S"), "status:", status, flush=True)
        if status == "completed":
            break
        if status in ("failed", "canceled"):
            sys.exit(f"Extract {number} ended with status {status}: {info}")
        time.sleep(30)

    (OUT_DIR / f"extract_{number}_status.json").write_text(json.dumps(info, indent=2))
    for name, link in info["downloadLinks"].items():
        url = link["url"]
        dest = OUT_DIR / Path(url).name
        with requests.get(url, headers=HEADERS, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        print(f"Downloaded {name}: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
