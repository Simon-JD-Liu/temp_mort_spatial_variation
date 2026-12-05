"""temp_remote B5: persistent products on Oak (run inside a CPU job).

From one embedding run (work/emb_<run>) + the manifest it writes to
$OAK/temp_remote/<release>/:
  patch_embeddings_f16.parquet   patch_id, product, variant, e000..e767 (float16, only if the
                                 fp16-autocast encoding was checked against fp32 in the pilot)
  county_decade_season_emb.parquet fips, decade, season, n_patches, n_usable, e000..e767 (float32
                                 mean over USABLE main patches; unprojected, no PCA)
  patch_qc.parquet               patch_id, product, missing_frac, median_nobs, mean_snowpct, usable
  patch_manifest.parquet         copy of the sampling manifest (locations, probabilities, seeds, grid)
  provenance.json                sources, composite / masking rules, software, model revision, checksums
  SHA256SUMS                     checksums of every file above
Usable patch: missing_frac <= MAX_MISSING (pixels with no valid observation).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
OAK = os.path.join(os.environ["OAK"], "temp_remote")
MAX_MISSING = 0.10


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--release", required=True, help="e.g. pilot_v1 or full_v1")
    ap.add_argument("--variant", default="T1_fp16")
    ap.add_argument("--write-patch-f16", action="store_true")
    a = ap.parse_args()

    emb_dir = os.path.join(ROOT, "work", f"emb_{a.run}")
    out = os.path.join(OAK, a.release)
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite existing release directory {out}")
    tmp = out + ".partial"
    os.makedirs(tmp)

    idx = pd.read_parquet(os.path.join(emb_dir, "index.parquet"))
    E = np.load(os.path.join(emb_dir, f"emb_{a.variant}.npy"))
    assert len(E) == len(idx), (len(E), len(idx))
    man = pd.read_parquet(os.path.join(ROOT, "work", "patch_manifest_v1.parquet"))
    idx = idx.merge(man[["patch_id", "fips", "decade", "is_main"]], on="patch_id", how="left", validate="m:1")
    idx["usable"] = idx.missing_frac <= MAX_MISSING
    cols = [f"e{i:03d}" for i in range(E.shape[1])]

    idx[["patch_id", "product", "missing_frac", "median_nobs", "mean_snowpct", "usable"]].to_parquet(
        os.path.join(tmp, "patch_qc.parquet"), index=False)
    if a.write_patch_f16:
        pe = pd.concat([idx[["patch_id", "product"]].assign(variant=a.variant),
                        pd.DataFrame(E.astype(np.float16), columns=cols)], axis=1)
        pe.to_parquet(os.path.join(tmp, "patch_embeddings_f16.parquet"), index=False)

    sel = idx["product"].isin(["summer", "winter"]) & idx.is_main
    rows = []
    for (f, d, s), g in idx[sel].groupby(["fips", "decade", "product"]):
        u = g[g.usable]
        mean = E[u.index].astype(np.float64).mean(0) if len(u) else np.full(E.shape[1], np.nan)
        rows.append(dict(fips=f, decade=d, season=s, n_patches=len(g), n_usable=len(u),
                         **dict(zip(cols, mean.astype(np.float32)))))
    cds = pd.DataFrame(rows)
    cds.to_parquet(os.path.join(tmp, "county_decade_season_emb.parquet"), index=False)
    shutil.copy2(os.path.join(ROOT, "work", "patch_manifest_v1.parquet"), os.path.join(tmp, "patch_manifest.parquet"))

    spec = os.path.join(os.environ["HOME"], "temp_remote")
    prov = {
        "release": a.release, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "embedding_run": a.run,
        "variant": a.variant, "usable_rule": f"missing_frac <= {MAX_MISSING}",
        "county_aggregation": "equal-weight mean of usable main patches (population-proportional sampling), float64 accumulate, stored float32, no PCA",
        "sources": {
            "landsat": {"1990s": "LANDSAT/LT05/C02/T1_L2 1994-1996", "2000s": "LANDSAT/LT05/C02/T1_L2 2004-2006",
                        "2010s": "LANDSAT/LC08/C02/T1_L2 2014-2016"},
            "seasons": {"summer": "Jun-Aug of each window year", "winter": "Dec(y-1)-Feb(y) for each window year"},
            "masking": "QA_PIXEL fill, dilated cloud, cirrus (L8), cloud, cloud shadow; QA_RADSAT != 0; snow kept",
            "composite": "per-pixel median of SR*2.75e-5-0.2, x10000, int16; nobs = valid obs count; snowpct",
            "grid": "EPSG:5070, 30 m, 224x224, upper-left snapped to Landsat ARD grid, EE default resampling",
            "population": "Falcone 2016 USGS block-level population density rasters, doi:10.5066/F74J0C6M",
            "counties": "CONUS_consistent_counties.gpkg (3,057 units)",
            "nlcd_pilot_probe": "USGS/NLCD_RELEASES/2019_REL/NLCD 2006, 2016"},
        "encoder": {"model": "ibm-nasa-geospatial/Prithvi-EO-1.0-100M", "files": open(os.path.join(spec, "env", "prithvi_files.tsv")).read(),
                    "input": "BLUE,GREEN,RED,NIR,SWIR1,SWIR2 reflectance x10000; (x-mean)/std from config.json; missing -> 0.0001",
                    "temporal": a.variant, "pooling": "mean of 196 patch tokens of the final normed layer (CLS excluded)"},
        "software": {"modules": open(os.path.join(spec, "env", "env_spec.txt")).read(),
                     "pip_lock": open(os.path.join(spec, "env", "requirements.lock.txt")).read()},
        "usgs_pop_zip_sha256": open(os.path.join(spec, "usgs_pop_sha256.tsv")).read(),
        "code_sha256": {f: sha256(os.path.join(spec, "src", f)) for f in sorted(os.listdir(os.path.join(spec, "src"))) if f.endswith(".py")},
        "note": "Re-extraction from the manifest is possible but not guaranteed bit-identical (upstream collections evolve).",
    }
    json.dump(prov, open(os.path.join(tmp, "provenance.json"), "w"), indent=1)
    with open(os.path.join(tmp, "SHA256SUMS"), "w") as fh:
        for f in sorted(os.listdir(tmp)):
            if f != "SHA256SUMS":
                fh.write(f"{sha256(os.path.join(tmp, f))}  {f}\n")
    os.rename(tmp, out)
    print(subprocess.run(["du", "-sh", out], capture_output=True, text=True).stdout)
    print(cds.groupby(["decade", "season"]).n_usable.describe())


if __name__ == "__main__":
    main()
