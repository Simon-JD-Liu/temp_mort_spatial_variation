#!/bin/bash
# temp_remote FULL extraction, step 1 (CPU only): GEE -> int16 staging shards in $SCRATCH.
# Approved by the user 2026-12-03 (owners partition). Free tier only: noncommercial project
# YOUR-GEE-PROJECT-ID (Contributor tier), computePixels streaming, no exports, no paid services.
# PARTS processes x WORKERS threads = 36 concurrent requests (project limit 40 on the
# high-volume endpoint). owners jobs can be preempted and are requeued automatically; on
# restart every part skips the (patch_id, product) pairs already saved and logged.
# Submit from $SCRATCH/temp_remote/logs:  sbatch $HOME/temp_remote/slurm/b31_full_fetch.sbatch
#SBATCH --job-name=tr_b31_fetch
#SBATCH --partition=owners
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.out
set -euo pipefail
PARTS=3
WORKERS=12
REDUCER="${REDUCER:-combined}"      # pixel-identical to "separate" (verified on 90 arrays)
ROOT="$SCRATCH/temp_remote"
echo "host=$(hostname) job=${SLURM_JOB_ID} restart=${SLURM_RESTART_COUNT:-0} start=$(date -Is) parts=$PARTS workers=$WORKERS reducer=$REDUCER"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
cd "$HOME/temp_remote/src"
[ -s "$ROOT/work/full_tasks_part0.csv" ] || python b30_full_tasks.py --parts $PARTS
pids=()
for k in $(seq 0 $((PARTS - 1))); do
  python b02_fetch_patches.py --tasks "$ROOT/work/full_tasks_part$k.csv" --run "full/part$k" \
         --endpoint highvolume --workers $WORKERS --reducer "$REDUCER" \
         >> "$ROOT/logs/b31_part${k}_${SLURM_JOB_ID}.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
du -sh "$ROOT/staging/full"
echo "end=$(date -Is) rc=$rc"
exit $rc
