"""temp_remote B4: pilot technical checks on PUBLIC image features only (no outcomes).

Reads the staged pilot shards (NLCD + QC arrays), the pilot embeddings from b03 and
the manifest, and writes $SCRATCH/temp_remote/work/pilot_checks/*.csv + summary.json.
Checks:
  1 input sanity        per-sensor / season band medians (x10000) vs Prithvi training means
  2 coverage            missing-pixel share and usable patches (missing <= 10%) per county-decade-season
  3 stability           cosine distance, same patch in adjacent single years vs different patches
  4 NLCD probe          ridge from embedding -> impervious %, developed / forest / crop / water share,
                        county-grouped 5-fold CV R2; L5 (2000s, NLCD 2006) vs L8 (2010s, NLCD 2016);
                        baseline = 6 band means + 6 band SDs of the same patch
  5 T=1 vs T=3          cosine similarity of the two encodings; probe R2 under each
  6 fp16 vs fp32        cosine similarity, max |diff| relative to embedding SD
  7 16 vs 32 patches    county mean of 16 vs 32 patches: distance relative to between-county distance
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
WORK = os.path.join(ROOT, "work")
STAGE = os.path.join(ROOT, "staging", "pilot")
EMB = os.path.join(WORK, "emb_pilot")
OUT = os.path.join(WORK, "pilot_checks")
os.makedirs(OUT, exist_ok=True)
PRITHVI_MEAN = [775.2, 1081.0, 1228.6, 2497.2, 2204.2, 1610.8]
BANDS = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
summary = {}

man = pd.read_parquet(os.path.join(WORK, "patch_manifest_v1.parquet"),
                      columns=["patch_id", "fips", "decade", "draw", "is_main"]).set_index("patch_id")
cty = pd.read_csv(os.path.join(ROOT, "inputs", "rs_counties_public.csv"), dtype={"fips": str}).set_index("fips")
idx = pd.read_parquet(os.path.join(EMB, "index.parquet"))
idx = idx.join(man, on="patch_id")
idx["noaa_region"] = cty.loc[idx.fips, "noaa_region"].fillna("none").values
E = {os.path.basename(f)[4:-4]: np.load(f) for f in glob.glob(os.path.join(EMB, "emb_*.npy"))}
print("embedding variants:", {k: v.shape for k, v in E.items()})
E1 = E["T1_fp16"]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---- 1 + NLCD targets + band stats: one pass over the shards -------------------------
band_rows, nlcd_rows = [], []
for f in sorted(glob.glob(os.path.join(STAGE, "shard_*.npz"))):
    z = np.load(f)
    for k in z.files:
        pid, prod, kind = k.split("|")
        if kind == "refl":
            r = z[k].astype("float32")
            ok = r[0] != -32768
            vals = r[:, ok] if ok.any() else np.full((6, 1), np.nan)
            band_rows.append(dict(patch_id=pid, product=prod,
                                  **{f"med_{b}": float(np.median(vals[i])) for i, b in enumerate(BANDS)},
                                  **{f"sd_{b}": float(np.std(vals[i])) for i, b in enumerate(BANDS)},
                                  neg_share=float((vals < 0).mean())))
        elif kind == "landcover":
            lc = z[k]
            imp = z[f"{pid}|nlcd|imperv"].astype("float32")
            v = lc > 0
            nlcd_rows.append(dict(patch_id=pid, imperv=float(imp[v].mean()),
                                  developed=float(np.isin(lc[v], [21, 22, 23, 24]).mean()),
                                  forest=float(np.isin(lc[v], [41, 42, 43]).mean()),
                                  crop=float((lc[v] == 82).mean()), water=float((lc[v] == 11).mean())))
bands = pd.DataFrame(band_rows).join(man[["decade"]], on="patch_id")
bands["sensor"] = np.where(bands["product"].isin(["stab_2015", "stab_2016"]) | (bands.decade == "2010s"), "L8", "L5")
sanity = bands[bands["product"].isin(["summer", "winter"])].groupby(["sensor", "product"])[
    [f"med_{b}" for b in BANDS] + ["neg_share"]].median().round(1)
sanity.loc[("prithvi_train_mean", ""), [f"med_{b}" for b in BANDS]] = PRITHVI_MEAN
sanity.to_csv(os.path.join(OUT, "c1_band_medians.csv"))
print(sanity)

# ---- 2 coverage -------------------------------------------------------------------------
seas = idx[idx["product"].isin(["summer", "winter"]) & idx.is_main].copy()
seas["usable"] = seas.missing_frac <= 0.10
cd = seas.groupby(["fips", "decade", "product", "noaa_region"]).agg(
    n=("usable", "size"), n_usable=("usable", "sum"), miss_mean=("missing_frac", "mean"),
    snow_mean=("mean_snowpct", "mean"), nobs_med=("median_nobs", "median")).reset_index()
cd["ok12"] = cd.n_usable >= 12
cov = cd.groupby(["product", "decade"]).agg(county_decades=("ok12", "size"), share_ok12=("ok12", "mean"),
                                            miss_mean=("miss_mean", "mean"), snow_mean=("snow_mean", "mean"),
                                            nobs_med=("nobs_med", "median")).round(3)
cov_reg = cd.groupby(["product", "noaa_region"]).ok12.mean().unstack(0).round(3)
cov.to_csv(os.path.join(OUT, "c2_coverage_by_decade.csv"))
cov_reg.to_csv(os.path.join(OUT, "c2_coverage_by_region.csv"))
print(cov); print(cov_reg)

# ---- 3 stability --------------------------------------------------------------------------
U = unit(E1)
pos = {(p, q): i for i, (p, q) in enumerate(zip(idx.patch_id, idx["product"]))}
stab = []
for sensor, (ya, yb) in {"L5": (1995, 1996), "L8": (2015, 2016)}.items():
    pids = sorted({p for p, q in pos if q == f"stab_{ya}" and (p, f"stab_{yb}") in pos})
    A = U[[pos[(p, f"stab_{ya}")] for p in pids]]
    B = U[[pos[(p, f"stab_{yb}")] for p in pids]]
    within = 1 - np.sum(A * B, 1)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pids))
    between = 1 - np.sum(A * B[perm], 1)
    stab.append(dict(sensor=sensor, years=f"{ya}-{yb}", n=len(pids), within_median=np.median(within),
                     between_median=np.median(between), ratio=np.median(within) / np.median(between)))
stab = pd.DataFrame(stab).round(4)
stab.to_csv(os.path.join(OUT, "c3_stability.csv"), index=False)
print(stab)

# ---- 4 + 5 NLCD probe ------------------------------------------------------------------------
nl = pd.DataFrame(nlcd_rows).join(man[["fips", "decade"]], on="patch_id")
probe = []
for v in [k for k in ("T1_fp16", "T3_fp16") if k in E]:
    for decade, sensor in (("2000s", "L5"), ("2010s", "L8")):
        d = nl[nl.decade == decade]
        rows = [pos.get((p, "summer")) for p in d.patch_id]
        keep = [r is not None for r in rows]
        d = d[keep]
        X = E[v][[r for r in rows if r is not None]]
        bs = bands[bands["product"].eq("summer")].set_index("patch_id").loc[d.patch_id]
        Xb = bs[[f"med_{b}" for b in BANDS] + [f"sd_{b}" for b in BANDS]].fillna(0).values
        for tgt in ("imperv", "developed", "forest", "crop", "water"):
            y = d[tgt].values
            for name, XX in (("embedding", X), ("band_stats", Xb)):
                mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
                pred = cross_val_predict(mdl, XX, y, groups=d.fips.values, cv=GroupKFold(5))
                probe.append(dict(variant=v, decade=decade, sensor=sensor, target=tgt, features=name,
                                  n=len(y), r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)))
probe = pd.DataFrame(probe)
probe_w = probe.pivot_table(index=["target", "features"], columns=["variant", "sensor"], values="r2").round(3)
probe.to_csv(os.path.join(OUT, "c4_nlcd_probe.csv"), index=False)
print(probe_w)
if "T3_fp16" in E:
    cs = np.sum(unit(E["T1_fp16"]) * unit(E["T3_fp16"]), 1)
    summary["T1_vs_T3_cosine_median"] = float(np.median(cs))

# ---- 6 fp16 vs fp32 ------------------------------------------------------------------------
for v16 in ("T1_fp16", "T3_fp16"):
    v32 = v16.replace("fp16", "fp32") + "_subset"
    if v32 in E:
        a, b = E[v16][: len(E[v32])], E[v32]
        summary[f"{v16}_vs_fp32"] = dict(n=len(b), cosine_min=float(np.min(np.sum(unit(a) * unit(b), 1))),
                                         max_abs_diff_over_sd=float(np.max(np.abs(a - b)) / b.std()),
                                         mean_abs_diff_over_sd=float(np.mean(np.abs(a - b)) / b.std()))

# ---- 7 16 vs 32 patches -------------------------------------------------------------------
sens = pd.read_csv(os.path.join(WORK, "pilot_sens_counties.csv"), dtype={"fips": str}).fips
s = idx[(idx["product"] == "summer") & (idx.decade == "2010s") & idx.fips.isin(sens)]
m16 = s[s.is_main].groupby("fips").apply(lambda g: E1[g.index].mean(0))
m32 = s.groupby("fips").apply(lambda g: E1[g.index].mean(0))
A16, A32 = np.stack(m16.values), np.stack(m32.loc[m16.index].values)
d_self = np.linalg.norm(A16 - A32, axis=1)
D = np.linalg.norm(A16[:, None] - A16[None], axis=2)
summary["n16_vs_32"] = dict(n_counties=len(A16), median_dist_16_vs_32=float(np.median(d_self)),
                            median_between_county=float(np.median(D[np.triu_indices(len(A16), 1)])),
                            ratio=float(np.median(d_self) / np.median(D[np.triu_indices(len(A16), 1)])))
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
