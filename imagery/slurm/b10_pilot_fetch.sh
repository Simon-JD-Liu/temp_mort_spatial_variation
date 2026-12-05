#!/bin/bash
# temp_remote B pilot: GEE fetch benchmark + pilot staging (interactive dev via srun, CPU only).
# Usage: srun -p dev -c 2 --mem=8G -t 02:00:00 bash b10_pilot_fetch.sh [final_workers]
set -euo pipefail
ROOT="$SCRATCH/temp_remote"
SRC="$HOME/temp_remote/src"
WORK="$ROOT/work"
FINAL_W="${1:-16}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
cd "$SRC"
[ -s "$WORK/pilot_tasks_main_rest.csv" ] || python b02a_make_pilot_tasks.py

head -n 601 "$WORK/pilot_tasks_main_rest.csv" > "$WORK/pilot_tasks_w16.csv"
{ head -n 1 "$WORK/pilot_tasks_main_rest.csv"; sed -n '602,1201p' "$WORK/pilot_tasks_main_rest.csv"; } > "$WORK/pilot_tasks_w32.csv"

python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_ep_standard.csv"   --run pilot --endpoint standard   --workers 8
python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_ep_highvolume.csv" --run pilot --endpoint highvolume --workers 8
python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_w16.csv"           --run pilot --endpoint highvolume --workers 16
python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_w32.csv"           --run pilot --endpoint highvolume --workers 32
python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_checks.csv"        --run pilot --endpoint highvolume --workers "$FINAL_W"
python b02_fetch_patches.py --tasks "$WORK/pilot_tasks_main_rest.csv"     --run pilot --endpoint highvolume --workers "$FINAL_W"

python - <<'PY'
import os, pandas as pd
lg = pd.read_csv(os.path.join(os.environ["SCRATCH"], "temp_remote/staging/pilot/requests_log.csv"))
lg["t_end"] = lg.t_end.astype(float)
print(lg.groupby(["endpoint", "workers"]).agg(n=("status", "size"), ok=("status", lambda s: (s == "ok").mean()),
      sec_median=("seconds", "median"), sec_p90=("seconds", lambda s: s.quantile(.9)),
      retries=("tries", lambda s: (s > 1).mean()),
      wall=("t_end", lambda s: s.max() - s.min())).assign(req_per_s=lambda d: d.n / d.wall).round(3))
print(lg[lg.product.isin(["summer", "winter"])].groupby("product")[["missing_frac", "median_nobs"]].describe().round(3).T)
print(lg[lg.status != "ok"].error.value_counts().head(10))
PY
du -sh "$ROOT/staging/pilot"
echo "end=$(date -Is)"
