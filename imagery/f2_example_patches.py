"""temp_remote F2 (Sherlock compute node, public data only): Figure 1 of the CS230 report.

Inputs : $HOME/temp_remote/fig1/{candidate_pairs.csv, candidate_counties.csv}  (public covariates, fips)
         $SCRATCH/temp_remote/work/patch_manifest_v1.parquet
         $SCRATCH/temp_remote/staging/{full/part0..2,pilot}/requests_log.csv + shard_*.npz  (int16 composites)
Steps  : 1) summer NDVI of every usable 2010s main patch of the candidate counties (usable = missing <= 10%);
         2) per pair, |difference in county median NDVI|; keep the 2 most different pairs (no shared county);
         3) per county, the patch usable in both seasons whose NDVI is closest to the county median;
         4) natural-colour figure, 2 pairs x (2 counties x summer/winter).
Outputs: $SCRATCH/temp_remote/work/fig1/{example_patches.pdf, example_patches.png, fig1_pairs_ranked.csv,
         fig1_selected.csv}
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HOME = os.path.join(os.environ["HOME"], "temp_remote", "fig1")
ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
OUT = os.path.join(ROOT, "work", "fig1")
os.makedirs(OUT, exist_ok=True)
MAX_MISSING = 0.10
N_SHOW = 2
ABBR = {"Alabama": "AL", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
        "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
        "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
        "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
        "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
        "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
        "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
        "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
        "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
        "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"}

# ---------- inputs
pairs = pd.read_csv(os.path.join(HOME, "candidate_pairs.csv"), dtype={"fips_a": str, "fips_b": str})
cty = pd.read_csv(os.path.join(HOME, "candidate_counties.csv"), dtype={"fips": str}).set_index("fips")
man = pd.read_parquet(os.path.join(ROOT, "work", "patch_manifest_v1.parquet"),
                      columns=["patch_id", "fips", "decade", "is_main"])
man["fips"] = man["fips"].astype(str).str.zfill(5)
man = man[man.is_main & (man.decade == "2010s") & man.fips.isin(cty.index)]
assert (man.groupby("fips").size() == 16).all() and man.fips.nunique() == len(cty), "manifest mismatch"

logs = []
for run in ["full/part0", "full/part1", "full/part2", "pilot"]:
    d = os.path.join(ROOT, "staging", run)
    lg = pd.read_csv(os.path.join(d, "requests_log.csv"), usecols=["patch_id", "product", "status", "shard"])
    lg = lg[(lg.status == "ok") & lg["product"].isin(["summer", "winter"])].copy()
    lg["path"] = d + "/" + lg["shard"]
    logs.append(lg)
idx = pd.concat(logs).drop_duplicates(["patch_id", "product"]).set_index(["patch_id", "product"])["path"]

_cache = {}


def load(pid, product):
    """(refl float32 reflectance [6,224,224] with NaN for missing, missing fraction) or None."""
    path = idx.get((pid, product))
    if path is None:
        return None
    if path not in _cache:
        _cache.clear()                      # one shard open at a time
        _cache[path] = np.load(path)
    z = _cache[path]
    r = z[f"{pid}|{product}|refl"].astype(np.float32)
    miss = r[0] == -32768
    r[:, miss] = np.nan
    return r / 10000.0, float(miss.mean())


MAX_WATER = 0.10       # patches with more open water are not used (water lowers NDVI without saying anything
                       # about trees or pavement)


def land_ndvi(r):
    """(mean NDVI over land pixels, open-water fraction). Water: MNDWI = (green - SWIR1)/(green + SWIR1) > 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        green, red, nir, swir1 = r[1], r[2], r[3], r[4]
        mndwi = (green - swir1) / (green + swir1)
        v = (nir - red) / (nir + red)
    ok = np.isfinite(mndwi) & np.isfinite(v)
    water = ok & (mndwi > 0)
    land = ok & ~water
    wf = float(water.sum() / max(ok.sum(), 1))
    return (float(v[land].mean()) if land.any() else np.nan), wf


# ---------- 1) summer land NDVI per usable patch (read grouped by shard to limit I/O)
man = man.assign(path=[idx.get((p, "summer")) for p in man.patch_id]).sort_values("path")
rows = []
for pid, f, path in zip(man.patch_id, man.fips, man.path):
    out = load(pid, "summer") if path is not None else None
    if out is None:
        rows.append((pid, f, np.nan, 1.0, np.nan))
        continue
    r, m = out
    v, wf = land_ndvi(r)
    use = (m <= MAX_MISSING) and (wf <= MAX_WATER)
    rows.append((pid, f, v if use else np.nan, m, wf))
pt = pd.DataFrame(rows, columns=["patch_id", "fips", "ndvi_summer", "missing_summer", "water_summer"])
cn = pt.groupby("fips").agg(ndvi_med=("ndvi_summer", "median"), n_usable=("ndvi_summer", "count"))
print(cn.describe().round(3).to_string(), flush=True)

# ---------- 2) rank pairs by greenness contrast
pairs = pairs.join(cn.ndvi_med.rename("ndvi_a"), on="fips_a").join(cn.ndvi_med.rename("ndvi_b"), on="fips_b")
pairs = pairs.join(cn.n_usable.rename("nu_a"), on="fips_a").join(cn.n_usable.rename("nu_b"), on="fips_b")
pairs = pairs[(pairs.nu_a >= 8) & (pairs.nu_b >= 8)].copy()
pairs["d_ndvi"] = (pairs.ndvi_a - pairs.ndvi_b).abs()
pairs = pairs.sort_values("d_ndvi", ascending=False)
pairs.to_csv(os.path.join(OUT, "fig1_pairs_ranked.csv"), index=False)
print(pairs.head(12).round(3).to_string(index=False), flush=True)

import argparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--show", nargs="*", default=[], help="pairs to draw as fipsA:fipsB (default: top N_SHOW)")
ap.add_argument("--out", default="example_patches")
args = ap.parse_args()
chosen, seen = [], set()
if args.show:
    for s in args.show:
        a_, b_ = s.split(":")
        m = pairs[((pairs.fips_a == a_) & (pairs.fips_b == b_)) | ((pairs.fips_a == b_) & (pairs.fips_b == a_))]
        assert len(m) == 1, f"pair {s} not among usable candidate pairs"
        chosen.append(m.iloc[0])
else:
    for _, p in pairs.iterrows():
        if {p.fips_a, p.fips_b} & seen:
            continue
        chosen.append(p)
        seen |= {p.fips_a, p.fips_b}
        if len(chosen) == N_SHOW:
            break


# ---------- 3) representative patch per county (usable in both seasons, NDVI nearest the median)
def representative(f):
    g = pt[(pt.fips == f) & pt.ndvi_summer.notna()].copy()
    g["dist"] = (g.ndvi_summer - cn.ndvi_med[f]).abs()
    for pid in g.sort_values("dist").patch_id:
        w = load(pid, "winter")
        if w is not None and w[1] <= MAX_MISSING:
            return pid, load(pid, "summer")[0], w[0]
    raise RuntimeError(f"no patch usable in both seasons for {f}")


panels, sel = [], []
for p in chosen:
    # greener county on the left
    a, b = (p.fips_a, p.fips_b) if p.ndvi_a >= p.ndvi_b else (p.fips_b, p.fips_a)
    for f in (a, b):
        pid, rs, rw = representative(f)
        c = cty.loc[f]
        lab = f"{c['name'].replace(' County', '').replace(' Parish', ' Par.')}, {ABBR.get(c.state, c.state)}"
        panels.append(dict(fips=f, pid=pid, rs=rs, rw=rw, label=lab, dens=np.exp(c.pop_density_log),
                           inc=c.pc_income_real / 1000, tsum=c.tmean_summer, ndvi=cn.ndvi_med[f]))
        sel.append(dict(fips=f, label=lab, patch_id=pid, census_dist=p.census_dist,
                        density_per_km2=np.exp(c.pop_density_log), pc_income_2015usd=c.pc_income_real,
                        urban_share=c.urban_share, tmean_summer=c.tmean_summer, tmean_winter=c.tmean_winter,
                        precip_mm=c.precip_annual_mm, ndvi_summer_median=cn.ndvi_med[f]))
pd.DataFrame(sel).to_csv(os.path.join(OUT, f"{args.out}_selected.csv"), index=False)


# ---------- 4) figure: one common stretch per season across all shown patches
def stretch_limits(key):
    v = np.concatenate([q[key][[2, 1, 0]].ravel() for q in panels])
    v = v[np.isfinite(v)]
    return np.percentile(v, 1), np.percentile(v, 99)


lims = {"rs": stretch_limits("rs"), "rw": stretch_limits("rw")}


def rgb(r, lo, hi):
    x = np.clip((r[[2, 1, 0]] - lo) / (hi - lo), 0, 1) ** (1 / 1.2)
    x = np.moveaxis(x, 0, -1)
    x[~np.isfinite(x).all(-1)] = 0.85
    return x


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
# manual layout in inches: 2 rows (pairs) x 2 county blocks x (summer, winter)
P, G1, G2, ML = 1.45, 0.04, 0.26, 0.10           # panel, gap within block, gap between blocks, left margin
HEAD, LAB, RG, MB = 0.02, 0.34, 0.10, 0.02       # top margin, county label band, gap between rows, bottom margin
NR = len(chosen)
W = 2 * ML + 4 * P + 2 * G1 + G2
H = HEAD + NR * (LAB + P) + (NR - 1) * RG + MB
fig = plt.figure(figsize=(W, H))
for k, q in enumerate(panels):
    row, blk = divmod(k, 2)
    x0 = ML + blk * (2 * P + G1 + G2)
    y0 = H - HEAD - row * (LAB + P + RG) - LAB - P            # bottom of this row's panels (inches)
    for s, key in enumerate(["rs", "rw"]):
        ax = fig.add_axes([(x0 + s * (P + G1)) / W, y0 / H, P / W, P / H])
        ax.imshow(rgb(q[key], *lims[key]), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
        ax.text(0.03, 0.97, ["Summer", "Winter"][s], transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                color="white", bbox=dict(boxstyle="square,pad=0.2", fc="black", ec="none", alpha=0.55))
    xc = (x0 + P + G1 / 2) / W
    fig.text(xc, (y0 + P + 0.19) / H, q["label"], ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.text(xc, (y0 + P + 0.04) / H, f"{q['dens']:,.0f} people/km² · ${q['inc']:.0f}k income per capita · "
             f"summer NDVI {q['ndvi']:.2f}", ha="center", va="bottom", fontsize=6.6, color="#333333")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"{args.out}.{ext}"), dpi=300)
print("saved", OUT, flush=True)
print(pd.DataFrame(sel).round(3).to_string(index=False))
