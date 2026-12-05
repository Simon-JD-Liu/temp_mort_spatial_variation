"""Download three historical Area Resource File (ARF/AHRF) county releases from NARA.

Source: National Archives series 571544 "Area Resource Files (ARF)" (unrestricted).
Each release carries only a rolling window of years, so one release per period:

    ARF Feb 2000   -> MDs 1970/1980/1990, hospital & STGH beds 1970/1975/1980/1990,
                      nursing-home beds 1971/73/76/78/80/82/86/91
    ARF Feb 2009   -> 2000s values (MDs 2000, STGH beds 2000-07, SNF/NF beds)
    ARF 2011-2012  -> 2010 values
    AHRF 2019-2020 -> later 2010s values (county file + county documentation)

Files are saved untouched (data + layout / technical documentation).
Output: ml_meta/data/raw/arf_nara/<release>/
Usage:  python3 -I 02_download_arf_nara.py
"""

from pathlib import Path

import requests

BASE = "https://catalog.archives.gov/medialz/electronic-records/rg-512/ARF/"
OUT = Path("/path/to/research/ml_meta/data/raw/arf_nara")

RELEASES = {
    "arf_2000_feb": ["ARF0200.TXT", "USR0200.DOC.txt", "ARF0200.DAT.txt"],
    "arf_2009_feb": ["ARF_2009_Tech_Doc_v2.pdf", "USR2009_v2.pdf", "arf2009_v2.asc.zip"],
    "arf_2011_2012": ["ARF_2011_Tech_Doc.xls", "arf2011.sas.txt", "USR2011.doc", "arf2011.asc.zip"],
    # added 2026-11-11: fills 2010s MDs / total beds / NF beds beyond the single 2010 value
    "ahrf_2019_2020": ["ARF_19-20C_EDOC.zip", "AHRF2020.asc.zip"],
}


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        expected = int(r.headers.get("Content-Length", 0))
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    size = tmp.stat().st_size
    if expected and size != expected:
        raise RuntimeError(f"{dest.name}: got {size} bytes, expected {expected}")
    tmp.rename(dest)
    print(f"downloaded {dest.name}: {size / 1e6:.1f} MB", flush=True)


def main():
    for release, files in RELEASES.items():
        folder = OUT / release
        folder.mkdir(parents=True, exist_ok=True)
        for name in files:
            download(BASE + name, folder / name)


if __name__ == "__main__":
    main()
