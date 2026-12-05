"""Download CDC US Diabetes Surveillance System (USDSS) county estimates, all years.

Indicators (adults 20+, age-adjusted percentage, both sexes, all races):
    151 diagnosed diabetes, 201 obesity, 202 physical inactivity
Series: 2004-2024, one consistent model-based method (BRFSS + Census);
the BRFSS survey methodology changed in 2011 (weighting / cell phones).

The USDSS web app has no bulk file; it calls the endpoint below, which
requires a Referer header from the app page.

Output: ml_meta/data/raw/cdc_usdss/
    usdss_<indicator>_raw.json.gz     untouched API response
    usdss_county_ageadj_2004_2024.csv tidy: fips, year, indicator, estimate, lower, upper
Usage:  python3 -I 03_download_cdc_diabetes.py
"""

import gzip
import json
from pathlib import Path

import pandas as pd
import requests

OUT = Path("/path/to/research/ml_meta/data/raw/cdc_usdss")
APP = "https://usdss.cdc.gov/diabetes/"
API = "https://usdss.cdc.gov/webapi/Diabetes/AllCountiesData"
HEADERS = {
    "Content-Type": "application/json; charset=utf-8",
    "Referer": APP + "surveillance.html",
    "Origin": "https://usdss.cdc.gov",
}
INDICATORS = {151: "diagnosed_diabetes", 201: "obesity", 202: "physical_inactivity"}
# Race=Total, Sex=Total, Age=Age-Adjusted, DataType=Percentage, Education=Total,
# Misc=None, Dataset=Adults aged 20+ (ids decoded from the app's InitAppData file)
FIXED = {"RaceID": 551, "SexID": 591, "AgeID": 635, "DataTypeID": 1113,
         "EducationID": 671, "MiscID": 701, "DatasetID": 1044}
INIT_FILE = "InitAppData_a76d04a7-0f44-4f44-9147-3be5354c46ba.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    init = requests.get(APP + INIT_FILE, headers=HEADERS, timeout=120).json()
    ids, labels = init["variablevalues"][0], init["variablevalues"][2]
    label = dict(zip(ids, labels))

    frames = []
    for ind, name in INDICATORS.items():
        payload = {"IndicatorID": ind, **FIXED}
        r = requests.post(API, headers=HEADERS, json=payload, timeout=600)
        r.raise_for_status()
        raw = r.content
        with gzip.open(OUT / f"usdss_{name}_raw.json.gz", "wb") as fh:
            fh.write(raw)

        df = pd.DataFrame(json.loads(raw)["MapData"])
        df["year"] = df["Year"].map(label).astype(int)
        df["indicator"] = name
        df = df.rename(columns={"CountyFIPS": "fips", "estimate": "estimate_pct",
                                "lowerlimit": "lower_pct", "upperlimit": "upper_pct"})
        frames.append(df[["fips", "CountyName", "year", "indicator",
                          "estimate_pct", "lower_pct", "upper_pct", "Suppressed"]])

        dup = df.duplicated(["fips", "year"]).sum()
        print(f"{name}: {len(df)} rows, years {df.year.min()}-{df.year.max()}, "
              f"counties/year {df.groupby('year').size().min()}-{df.groupby('year').size().max()}, "
              f"missing estimate {df.estimate_pct.isna().sum()}, duplicate fips-year {dup}")

    tidy = pd.concat(frames, ignore_index=True)
    tidy.to_csv(OUT / "usdss_county_ageadj_2004_2024.csv", index=False)
    print("saved", OUT / "usdss_county_ageadj_2004_2024.csv", tidy.shape)


if __name__ == "__main__":
    main()
