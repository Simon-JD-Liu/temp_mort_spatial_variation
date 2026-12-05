#!/bin/bash
# temp_remote: EECU cost test of the single-pass ("combined") composite reducer.
#   1. equivalence: 30 pilot patches re-fetched with --reducer combined (high-volume endpoint)
#      and compared pixel by pixel with the pilot arrays (separate reducers)
#   2. cost: 300 NOT-yet-fetched pilot main patches with --reducer combined on the STANDARD
#      endpoint, so their EECU appear alone under compute_type "online" in Cloud Monitoring
# Usage: srun -p dev -c 2 --mem=8G -t 00:40:00 bash b11_cost_test.sh
set -euo pipefail
ROOT="$SCRATCH/temp_remote"; WORK="$ROOT/work"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
cd "$HOME/temp_remote/src"
python - <<'PY'
import os, pandas as pd
W = os.path.join(os.environ["SCRATCH"], "temp_remote/work")
lg = pd.read_csv(os.path.join(os.environ["SCRATCH"], "temp_remote/staging/pilot/requests_log.csv"))
done = set(zip(lg.patch_id[lg.status == "ok"], lg["product"][lg.status == "ok"]))
pd.read_csv(f"{W}/pilot_tasks_ep_standard.csv").head(30).to_csv(f"{W}/cost_equiv_tasks.csv", index=False)
rest = pd.read_csv(f"{W}/pilot_tasks_main_rest.csv")
rest = rest[[(p, q) not in done for p, q in zip(rest.patch_id, rest["product"])]]
rest.tail(300).to_csv(f"{W}/cost_test_tasks.csv", index=False)
print("equiv 30, cost", len(rest.tail(300)), "of", len(rest), "unfetched")
PY
python b02_fetch_patches.py --tasks "$WORK/cost_equiv_tasks.csv" --run cost_equiv --endpoint highvolume --workers 8 --reducer combined
echo "COST TEST (standard endpoint) start=$(date -Is)"
python b02_fetch_patches.py --tasks "$WORK/cost_test_tasks.csv" --run cost_test --endpoint standard --workers 8 --reducer combined
echo "COST TEST end=$(date -Is)"
python - <<'PY'
import glob, os, numpy as np
S = os.path.join(os.environ["SCRATCH"], "temp_remote/staging")
def load(run):
    d = {}
    for f in glob.glob(f"{S}/{run}/shard_*.npz"):
        z = np.load(f); d.update({k: z[k] for k in z.files})
    return d
new, old = load("cost_equiv"), load("pilot")
keys = [k for k in new if k in old]
same = {kind: all(np.array_equal(new[k], old[k]) for k in keys if k.endswith(kind)) for kind in ("|refl", "|nobs", "|snowpct")}
maxdiff = max(int(np.abs(new[k].astype(int) - old[k].astype(int)).max()) for k in keys)
print(f"equivalence on {len(keys)} arrays: identical={same}; max |diff|={maxdiff}")
PY
echo "end=$(date -Is)"
