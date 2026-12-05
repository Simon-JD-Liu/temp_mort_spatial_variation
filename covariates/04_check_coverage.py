"""Coverage diagnostic: how many mortality-panel counties each raw source covers.

For every NHGIS table x year and every ARF field x year, count the counties of the
mortality panel (winter_amplification/data/monthly_exposure_matched.parquet, 3,057
counties) that match by 5-digit FIPS directly AND have a usable value
(all estimate cells non-missing and non-negative; 1970 negatives = suppressed).
No crosswalk is applied here: unmatched counties show what a crosswalk must fix.

Output: ml_meta/data/diagnostics/
    coverage_nhgis.csv, coverage_arf.csv, unmatched_fips_by_source.csv
Usage:  python3 -I 04_check_coverage.py
"""

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/path/to/research")
RAW = ROOT / "ml_meta/data/raw"
OUT = ROOT / "ml_meta/data/diagnostics"
MORT = ROOT / "winter_amplification/data/monthly_exposure_matched.parquet"


def mortality_fips():
    t = pq.read_table(MORT, columns=["fips"]).to_pandas()
    return set(t["fips"].astype(str).str.zfill(5).unique())


def fips_from_gisjoin(gj):
    # NHGIS county GISJOIN: G + state(2)+'0' + county(3)+'0'
    return gj.str[1:3] + gj.str[4:7]


# ------------------------------------------------------------------ NHGIS
def nhgis_coverage(mort):
    z = zipfile.ZipFile(RAW / "nhgis/nhgis0001_csv.zip")
    rows, unmatched = [], []
    for name in z.namelist():
        if not name.endswith(".csv"):
            continue
        df = pd.read_csv(z.open(name), encoding="latin-1", skiprows=[1], low_memory=False)
        df["fips"] = fips_from_gisjoin(df["GISJOIN"])
        is_ts = "ts_nominal" in name
        years = df["YEAR"].astype(str).unique() if is_ts else [str(df["YEAR"].iloc[0])]
        data_cols = [c for c in df.columns if re.fullmatch(r"[A-Z0-9]{3,4}(E?\d{3}|[A-Z]{2})", c)
                     and c not in ("YEAR", "STATE", "COUNTY")]
        if is_ts:  # estimates are exactly table(3) + 2 letters; ACS margins end in 'M'
            data_cols = [c for c in data_cols if re.fullmatch(r"[A-Z0-9]{3}[A-Z]{2}", c)]
        else:  # ACS: keep estimates only (E), drop margins (M); drop geography id columns
            data_cols = [c for c in data_cols if not re.fullmatch(r"[A-Z0-9]{3,4}M\d{3}", c)
                         and re.search(r"\d{3}$", c)]
        for yr in years:
            d = df[df["YEAR"].astype(str) == yr] if is_ts else df
            d = d[d["fips"].isin(mort)]
            src = "ts_nominal" if is_ts else re.search(r"_(ds\d+)_", name).group(1)
            unmatched.append({"source": f"nhgis_{src}_{yr}", "n_unmatched": len(mort - set(d["fips"])),
                              "unmatched_fips": " ".join(sorted(mort - set(d["fips"])))})
            prefixes = sorted({c[:3] if is_ts else re.sub(r"E?\d{3}$", "", c) for c in data_cols})
            for p in prefixes:
                cols = [c for c in data_cols if c.startswith(p)]
                vals = d[cols].apply(pd.to_numeric, errors="coerce")
                if is_ts and vals.isna().all().all():
                    continue  # table not tabulated for this year
                ok = vals.notna().all(axis=1) & (vals >= 0).all(axis=1)
                rows.append({"source": src, "year": yr, "table_prefix": p, "n_cols": len(cols),
                             "n_mort_matched": len(d), "n_mort_usable": int(ok.sum())})
    return pd.DataFrame(rows), unmatched


# ------------------------------------------------------------------ ARF
FIELDS = ["F08857", "F08921", "F08922", "F04359", "F09782", "F11047", "F12142", "F13212", "F13216"]


def yy(s):
    y = int(s)
    return 1900 + y if y >= 40 else 2000 + y


def arf_layout(release):
    """Return list of (field, year, start0, end0) using each release's layout file."""
    out = []
    if release == "arf_2000_feb":
        for line in open(RAW / "arf_nara/arf_2000_feb/ARF0200.TXT", encoding="latin-1"):
            m = re.match(r"\s*(F\d{5})-(\d\d)\s*\|\s*(\d{5})-(\d{5})", line)
            if m and m.group(1) in FIELDS:
                out.append((m.group(1), yy(m.group(2)), int(m.group(3)) - 1, int(m.group(4))))
    elif release == "arf_2009_feb":
        doc = RAW / "arf_nara/arf_2009_feb/ARF_2009_Tech_Doc_v2.pdf"
        txt = __import__("subprocess").run(["pdftotext", "-layout", str(doc), "-"],
                                           capture_output=True, text=True).stdout
        for line in txt.splitlines():
            m = re.match(r"\s*(F\d{5})-(\d\d)\s+(\d{5})-(\d{5})", line)
            if m and m.group(1) in FIELDS:
                out.append((m.group(1), yy(m.group(2)), int(m.group(3)) - 1, int(m.group(4))))
    else:
        if release == "ahrf_2019_2020":
            z = zipfile.ZipFile(RAW / "arf_nara/ahrf_2019_2020/ARF_19-20C_EDOC.zip")
            lines = z.read("AHRF2019-2020.sas.txt").decode("latin-1").splitlines()
        else:
            lines = open(RAW / "arf_nara/arf_2011_2012/arf2011.sas.txt", encoding="latin-1")
        for line in lines:
            m = re.search(r"@(\d{5})\s+f(\d{5})(\d\d)\s+\$?\s*(\d+)\.", line)
            if m and "F" + m.group(2) in FIELDS:
                s = int(m.group(1)) - 1
                out.append(("F" + m.group(2), yy(m.group(3)), s, s + int(m.group(4))))
    return out


def arf_records(release):
    if release == "arf_2000_feb":
        raw = (RAW / "arf_nara/arf_2000_feb/ARF0200.DAT.txt").read_bytes()
    else:
        zp = {"arf_2009_feb": "arf_2009_feb/arf2009_v2.asc.zip",
              "arf_2011_2012": "arf_2011_2012/arf2011.asc.zip",
              "ahrf_2019_2020": "ahrf_2019_2020/AHRF2020.asc.zip"}[release]
        z = zipfile.ZipFile(RAW / "arf_nara" / zp)
        raw = z.read(z.namelist()[0])
    return [l.decode("latin-1") for l in raw.split(b"\n") if l.strip()]


def arf_coverage(mort):
    rows, unmatched = [], []
    for rel in ["arf_2000_feb", "arf_2009_feb", "arf_2011_2012", "ahrf_2019_2020"]:
        layout = arf_layout(rel)
        recs = arf_records(rel)
        fips = [r[1:6] for r in recs]  # FIPS state+county at positions 2-6
        keep = [i for i, f in enumerate(fips) if f in mort]
        unmatched.append({"source": rel, "n_unmatched": len(mort - set(fips)),
                          "unmatched_fips": " ".join(sorted(mort - set(fips)))})
        for field, year, s, e in layout:
            vals = pd.to_numeric(pd.Series([recs[i][s:e] for i in keep]).str.strip(), errors="coerce")
            rows.append({"release": rel, "field": field, "year": year,
                         "n_records": len(recs), "n_mort_matched": len(keep),
                         "n_mort_usable": int(vals.notna().sum())})
    return pd.DataFrame(rows), unmatched


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mort = mortality_fips()
    print("mortality counties:", len(mort))
    nh, un1 = nhgis_coverage(mort)
    nh.to_csv(OUT / "coverage_nhgis.csv", index=False)
    arf, un2 = arf_coverage(mort)
    arf.to_csv(OUT / "coverage_arf.csv", index=False)
    pd.DataFrame(un1 + un2).to_csv(OUT / "unmatched_fips_by_source.csv", index=False)
    print(pd.DataFrame(un1 + un2)[["source", "n_unmatched"]].to_string(index=False))


if __name__ == "__main__":
    main()
