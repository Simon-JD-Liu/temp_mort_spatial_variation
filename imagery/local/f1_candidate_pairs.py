"""Figure 1 step 1 (local, public covariates only): county pairs that look alike in census + climate.

Pairs are drawn from development-pool counties, 2010s. Similarity uses six standardized variables:
log population density, log real per-capita income, urban share, summer and winter mean temperature,
log annual precipitation. Output: candidate pairs (fips only + public covariates) to send to Sherlock,
where image greenness (NDVI) decides which pairs differ most in what the images show.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
X_PATH = "/path/to/research/ml_meta/data/county_decade_X_imputed.parquet"
SPLIT = "/path/to/research/ml_meta/data/split_ea2004/county_ea2004_split.csv"
N_PAIRS = 150

cols = ["fips", "decade", "pop_density_log", "pc_income_real", "urban_share",
        "tmean_summer", "tmean_winter", "precip_annual_mm"]
x = pd.read_parquet(X_PATH, columns=cols)
x = x[x.decade == "2010s"].drop(columns="decade")
split = pd.read_csv(SPLIT, dtype={"fips": str})[["fips", "set"]]
names = pd.read_csv(OUT / "county_names.csv", dtype={"fips": str})
x = x.merge(split, on="fips", how="left", validate="1:1").merge(names, on="fips", how="left", validate="1:1")
assert x["set"].notna().all() and x["name"].notna().all(), "unmatched fips"
x = x[x["set"] != "Test"].reset_index(drop=True)
assert len(x) == 2586, len(x)

# settled places only, so that image patches show neighbourhoods rather than open land
x = x[x.urban_share >= 0.5].reset_index(drop=True)
feat = pd.DataFrame({
    "dens": x.pop_density_log, "inc": np.log(x.pc_income_real), "urban": x.urban_share,
    "tsum": x.tmean_summer, "twin": x.tmean_winter, "prec": np.log(x.precip_annual_mm)})
z = ((feat - feat.mean()) / feat.std()).to_numpy()
d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
iu = np.triu_indices(len(x), k=1)
order = np.argsort(d[iu])
pairs, used = [], set()
for k in order:
    i, j = iu[0][k], iu[1][k]
    if x.state[i] == x.state[j]:          # different states: the pair is not just two halves of one metro
        continue
    pairs.append((x.fips[i], x.fips[j], d[i, j]))
    if len(pairs) == N_PAIRS:
        break
pp = pd.DataFrame(pairs, columns=["fips_a", "fips_b", "census_dist"])
print(f"{len(x)} settled dev counties; {len(pp)} pairs; census distance range "
      f"{pp.census_dist.min():.3f}-{pp.census_dist.max():.3f} (SD units, 6 vars)")
pp.to_csv(OUT / "candidate_pairs.csv", index=False)
keep = sorted(set(pp.fips_a) | set(pp.fips_b))
x[x.fips.isin(keep)].drop(columns="set").to_csv(OUT / "candidate_counties.csv", index=False)
print(f"{len(keep)} candidate counties written")
