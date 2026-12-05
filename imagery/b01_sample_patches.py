"""temp_remote B1: population-proportional patch locations (public inputs only).

For every county x decade, draw 32 cells of the USGS block-level population density
raster (Falcone 2016, doi:10.5066/F74J0C6M) with probability proportional to density
(cell area is constant within a raster), without replacement unless the county has
fewer than 32 positive cells. Draw order is kept: the first 16 draws form the main
sample (a valid 16-draw), draws 17-32 are used only for the 16-vs-32 sensitivity.
Winter and summer use the same locations.

Patch grid: EPSG:5070 (NAD83 Conus Albers, identical parameters to the raster),
224 x 224 pixels of 30 m, upper-left corner snapped to the Landsat ARD 30 m grid.

Usage (inside a Slurm job):  python b01_sample_patches.py
Inputs : $SCRATCH/temp_remote/inputs/{rs_counties_public.csv, CONUS_consistent_counties.gpkg,
         usgs_pop/<year>/...}
Output : $SCRATCH/temp_remote/work/patch_manifest_v1.parquet (+ summary printed)
"""
import glob
import os
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
INP = os.path.join(ROOT, "inputs")
OUT = os.path.join(ROOT, "work", "patch_manifest_v1.parquet")

DECADES = {"1990s": 1990, "2000s": 2000, "2010s": 2010}
K_TOTAL, K_MAIN = 32, 16
BASE_SEED = 20261203
PX, NPX = 30.0, 224
ARD_X0, ARD_Y0 = -2565585.0, 3314805.0   # Landsat ARD CONUS grid origin (EPSG:5070)


def find_raster(year):
    hits = [p for p in glob.glob(os.path.join(INP, "usgs_pop", str(year), "**", "*"), recursive=True)
            if p.lower().endswith((".tif", ".img", "hdr.adf"))]
    if len(hits) != 1:
        raise RuntimeError(f"expected one raster for {year}, found {hits}")
    return hits[0] if not hits[0].endswith("hdr.adf") else os.path.dirname(hits[0])


def sample_county(src, geom, rng):
    win = from_bounds(*geom.bounds, transform=src.transform).round_offsets().round_lengths()
    arr = src.read(1, window=win, boundless=True, fill_value=0).astype("float64")
    tr = src.window_transform(win)
    inside = geometry_mask([geom], out_shape=arr.shape, transform=tr, invert=True)
    if inside.sum() == 0:                                   # tiny polygon: touch rule
        inside = geometry_mask([geom], out_shape=arr.shape, transform=tr, invert=True, all_touched=True)
    if src.nodata is not None:
        arr[arr == src.nodata] = 0.0
    arr[arr < 0] = 0.0
    idx = np.flatnonzero(inside)
    w = arr.ravel()[idx]
    fallback = bool(w.sum() <= 0)
    p = np.full(len(w), 1.0 / len(w)) if fallback else w / w.sum()
    n_pos = int((p > 0).sum())
    replace = n_pos < K_TOTAL
    pick = rng.choice(len(w), size=K_TOTAL, replace=replace, p=p)
    rows, cols = np.unravel_index(idx[pick], arr.shape)
    jx, jy = rng.uniform(0, 1, K_TOTAL), rng.uniform(0, 1, K_TOTAL)
    x = tr.c + (cols + jx) * tr.a
    y = tr.f + (rows + jy) * tr.e
    return dict(x=x, y=y, density=w[pick], p_cell=p[pick], cell=idx[pick],
                n_cells=len(w), n_pos_cells=n_pos, replace=replace, fallback_uniform=fallback)


def main():
    t0 = time.time()
    cty = pd.read_csv(os.path.join(INP, "rs_counties_public.csv"), dtype={"fips": str})
    g = gpd.read_file(os.path.join(INP, "CONUS_consistent_counties.gpkg"))[["GEOID", "geometry"]]
    g = g[g["GEOID"].isin(cty["fips"])].sort_values("GEOID").reset_index(drop=True)
    assert len(g) == len(cty) == 3057, (len(g), len(cty))
    to_ll = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    recs = []
    for d_i, (decade, year) in enumerate(DECADES.items()):
        path = find_raster(year)
        with rasterio.open(path) as src:
            print(f"{decade}: {path} crs={src.crs.to_string()} res={src.res} dtype={src.dtypes[0]} nodata={src.nodata}", flush=True)
            gg = g.to_crs(src.crs)
            for fips, geom in zip(gg["GEOID"], gg.geometry):
                seed = BASE_SEED + int(fips) * 10 + d_i
                s = sample_county(src, geom, np.random.default_rng(seed))
                # raster CRS equals EPSG:5070 parameters; snap patch upper-left to ARD grid
                ulx = ARD_X0 + np.round((s["x"] - NPX / 2 * PX - ARD_X0) / PX) * PX
                uly = ARD_Y0 + np.round((s["y"] + NPX / 2 * PX - ARD_Y0) / PX) * PX
                cx, cy = ulx + NPX / 2 * PX, uly - NPX / 2 * PX
                lon, lat = to_ll.transform(cx, cy)
                main_cells = s["cell"][:K_MAIN]
                for k in range(K_TOTAL):
                    recs.append(dict(
                        patch_id=f"{fips}_{decade}_{k:02d}", fips=fips, decade=decade, draw=k,
                        is_main=k < K_MAIN, pop_year=year, cx_5070=cx[k], cy_5070=cy[k],
                        ulx_5070=ulx[k], uly_5070=uly[k], lon=lon[k], lat=lat[k],
                        density_pkm2=s["density"][k], p_cell=s["p_cell"][k],
                        mult_in_main=int((main_cells == s["cell"][k]).sum()) if k < K_MAIN else np.nan,
                        n_cells=s["n_cells"], n_pos_cells=s["n_pos_cells"],
                        with_replacement=s["replace"], fallback_uniform=s["fallback_uniform"],
                        seed=seed, crs="EPSG:5070", px_m=PX, npx=NPX))
        print(f"  done {decade} at {time.time()-t0:.0f}s", flush=True)
    m = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    m.to_parquet(OUT, index=False)
    by = m[m.is_main].groupby("decade")
    print(m.shape, "rows written to", OUT)
    print("counties with replacement:", m.groupby("decade")["with_replacement"].apply(lambda s: s[::K_TOTAL].sum()).to_dict())
    print("counties with uniform fallback:", m.groupby("decade")["fallback_uniform"].apply(lambda s: s[::K_TOTAL].sum()).to_dict())
    print("main draws sharing a cell (mult>1):", by["mult_in_main"].apply(lambda s: int((s > 1).sum())).to_dict())
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
