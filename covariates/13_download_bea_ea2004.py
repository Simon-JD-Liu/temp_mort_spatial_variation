"""Download the BEA Economic Area 2004 definitions (179 EAs) used for the EA-blocked split.

BEA's own county list page (bea.gov/regional/docs/econlist.cfm) is offline, so the
county -> EA assignment comes from the Penn State "Labor-sheds for Regional Analysis"
county files (column BEA2004 = official BEA 2004 EA code; checked against BEA's code
list in rea1104.xls by 14_ea_split.R).

Files -> ml_meta/data/raw/bea_ea/ (raw, untouched):
    counties00_psu.csv   Penn State county file, 2000 counties (FIPS, Pop00, BEA2004, ...)
    counties10_psu.csv   Penn State county file, 2010 counties (FIPS, Pop10, BEA2004, ...)
    rea1104.xls          BEA news release tables, Nov 2004: EA codes 001-179 and names
    1104Econ-Areas.pdf   Survey of Current Business article "2004 Redefinition of the BEA
                         Economic Areas" (method documentation)
Usage: python3 -I 13_download_bea_ea2004.py
"""

from pathlib import Path

import requests

OUT = Path("/path/to/research/ml_meta/data/raw/bea_ea")
FILES = {
    "counties00_psu.csv": "https://sites.psu.edu/psucz/files/2018/09/counties00-2jljyw7.csv",
    "counties10_psu.csv": "https://sites.psu.edu/psucz/files/2018/09/counties10-zqvz0r.csv",
    "rea1104.xls": "https://www.bea.gov/sites/default/files/newsreleases/general/2004/xls/rea1104.xls",
    "1104Econ-Areas.pdf": "https://apps.bea.gov/scb/pdf/2004/11November/1104Econ-Areas.pdf",
}
HEADERS = {"User-Agent": "Mozilla/5.0"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        r = requests.get(url, headers=HEADERS, timeout=120)
        r.raise_for_status()
        (OUT / name).write_bytes(r.content)
        print(f"{name}: {len(r.content):,} bytes  <- {url}")


if __name__ == "__main__":
    main()
