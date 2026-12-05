"""temp_remote B2a: pilot task lists (public inputs only; no outcome information).

Pilot counties: within each NOAA-9 region (+ DC's NA), terciles of 2000 census
population; 6 counties per stratum, seed 20261203 (about 160 counties).
Tasks written to $SCRATCH/temp_remote/work/pilot_tasks_<part>.csv:
  main  : 16 main patches x 3 decades x {summer, winter}
  stab  : draw 0 of the 1990s patch -> stab_1995, stab_1996; of the 2010s patch -> stab_2015, stab_2016
  nlcd  : draws 0-3 of 2000s and 2010s patches -> NLCD 2006 / 2016
  sens  : draws 16-31, 2010s summer, for the 30 pilot counties whose 32 draws are most spread out
The main tasks are split into an endpoint test (two disjoint 300-request sets) and the rest.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
WORK = os.path.join(ROOT, "work")
SEED = 20261203

man = pd.read_parquet(os.path.join(WORK, "patch_manifest_v1.parquet"))
cty = pd.read_csv(os.path.join(ROOT, "inputs", "rs_counties_public.csv"), dtype={"fips": str})
cty["noaa_region"] = cty["noaa_region"].fillna("none")
cty["pop_t"] = cty.groupby("noaa_region")["pop2000"].transform(          # DC is a 1-county group
    lambda s: pd.qcut(s.rank(method="first"), min(3, len(s)), labels=False) if len(s) > 1 else 0)
rng = np.random.default_rng(SEED)
pilot = (cty.groupby(["noaa_region", "pop_t"], group_keys=False)
         .apply(lambda g: g.sample(min(6, len(g)), random_state=int(rng.integers(1e9)))))
pf = set(pilot.fips)
print("pilot counties:", len(pf), pilot.groupby("noaa_region").size().to_dict())

m = man[man.fips.isin(pf)]
main = m[m.is_main]
t_main = pd.concat([pd.DataFrame({"patch_id": main.patch_id, "product": s}) for s in ("summer", "winter")])
t_main = t_main.sample(frac=1, random_state=SEED).reset_index(drop=True)      # mix decades/seasons/regions
t_ep_std, t_ep_hv, t_rest = t_main.iloc[:300], t_main.iloc[300:600], t_main.iloc[600:]

d0 = m[m.draw == 0]
t_stab = pd.concat([
    pd.DataFrame({"patch_id": d0[d0.decade == "1990s"].patch_id, "product": "stab_1995"}),
    pd.DataFrame({"patch_id": d0[d0.decade == "1990s"].patch_id, "product": "stab_1996"}),
    pd.DataFrame({"patch_id": d0[d0.decade == "2010s"].patch_id, "product": "stab_2015"}),
    pd.DataFrame({"patch_id": d0[d0.decade == "2010s"].patch_id, "product": "stab_2016"})])
t_nlcd = pd.DataFrame({"patch_id": m[(m.draw < 4) & m.decade.isin(["2000s", "2010s"])].patch_id, "product": "nlcd"})

m10 = m[m.decade == "2010s"]
spread = m10.groupby("fips").apply(lambda g: float(np.hypot(g.cx_5070 - g.cx_5070.mean(), g.cy_5070 - g.cy_5070.mean()).mean()))
sens_f = spread.sort_values(ascending=False).index[:30]
t_sens = pd.DataFrame({"patch_id": m10[m10.fips.isin(sens_f) & ~m10.is_main].patch_id, "product": "summer"})

parts = {"ep_standard": t_ep_std, "ep_highvolume": t_ep_hv, "main_rest": t_rest,
         "checks": pd.concat([t_stab, t_nlcd, t_sens])}
for k, v in parts.items():
    v.to_csv(os.path.join(WORK, f"pilot_tasks_{k}.csv"), index=False)
    print(k, len(v))
pilot[["fips", "noaa_region", "pop_t", "pop2000"]].to_csv(os.path.join(WORK, "pilot_counties.csv"), index=False)
pd.Series(sens_f, name="fips").to_csv(os.path.join(WORK, "pilot_sens_counties.csv"), index=False)
