"""temp_remote B30: full-extraction task lists (public sampling coordinates only).

All 3,057 counties (development pool AND the 471 test counties: public imagery only, the
user decided 2026-12-03) x 3 decades x 16 main patches x {summer, winter} = 293,472 requests.
Ordering: every summer request before any winter request (so a time-limited run still ends
with a complete, balanced season), shuffled within season (seed 20261204), then dealt
round-robin into N parts for N concurrent fetch processes.
Usage: python b30_full_tasks.py --parts 3   ->  work/full_tasks_part{k}.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.environ["SCRATCH"], "temp_remote")
ap = argparse.ArgumentParser()
ap.add_argument("--parts", type=int, default=3)
a = ap.parse_args()

man = pd.read_parquet(os.path.join(ROOT, "work", "patch_manifest_v1.parquet"), columns=["patch_id", "is_main"])
main = man.loc[man.is_main, "patch_id"]
assert len(main) == 3057 * 3 * 16, len(main)
rng = np.random.default_rng(20261204)
parts = []
for season in ("summer", "winter"):
    ids = main.values[rng.permutation(len(main))]
    parts.append(pd.DataFrame({"patch_id": ids, "product": season}))
tasks = pd.concat(parts, ignore_index=True)
# pilot reuse: identical (patch_id, product) composites already staged in the pilot are not re-requested
plog = pd.read_csv(os.path.join(ROOT, "staging", "pilot", "requests_log.csv"))
pdone = set(zip(plog.patch_id[plog.status == "ok"], plog["product"][plog.status == "ok"]))
reuse = np.array([(p, q) in pdone for p, q in zip(tasks.patch_id, tasks["product"])])
print(f"reused from pilot: {reuse.sum()} of {len(tasks)}")
tasks = tasks[~reuse].reset_index(drop=True)
tasks["part"] = np.arange(len(tasks)) % a.parts
for k, g in tasks.groupby("part"):
    g[["patch_id", "product"]].to_csv(os.path.join(ROOT, "work", f"full_tasks_part{k}.csv"), index=False)
    print(k, len(g), g["product"].value_counts().to_dict())
