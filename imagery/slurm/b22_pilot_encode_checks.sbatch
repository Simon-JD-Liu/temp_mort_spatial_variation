#!/bin/bash
# temp_remote pilot: encode all staged pilot patches (T=1 and T=3, fp16, fp32 subset), run the
# technical checks, and keep the pilot SUMMARIES on Oak (pilot pixels / embeddings stay temporary).
# Submit with --dependency=afterok:<pilot fetch job id>.
#SBATCH --job-name=tr_b22_pilot
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
ROOT="$SCRATCH/temp_remote"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$HOME/temp_remote/src"
python b03_encode_patches.py --run pilot --variants T1_fp16,T3_fp16 --fp32-subset 512 --batch 128
python b04_pilot_checks.py

DEST="$OAK/temp_remote/pilot_v1"
if [ -e "$DEST" ]; then echo "exists, not overwriting: $DEST"; exit 2; fi
mkdir -p "$DEST.partial"
cp -p "$ROOT"/work/pilot_checks/* "$DEST.partial/"
cp -p "$ROOT/work/emb_pilot/bench.json" "$DEST.partial/encode_bench_pilot.json"
cp -p "$ROOT/work/emb_pilot_gpubench_b128/bench.json" "$DEST.partial/encode_bench_rtx2080ti_b128.json" 2>/dev/null || true
cp -p "$ROOT/staging/pilot/requests_log.csv" "$DEST.partial/gee_requests_log.csv"
cp -p "$ROOT"/work/pilot_counties.csv "$ROOT"/work/pilot_sens_counties.csv "$DEST.partial/"
cp -p "$HOME"/temp_remote/env/prithvi_files.tsv "$HOME"/temp_remote/env/env_spec.txt "$HOME"/temp_remote/env/requirements.lock.txt "$HOME"/temp_remote/usgs_pop_sha256.tsv "$DEST.partial/"
(cd "$DEST.partial" && sha256sum * > SHA256SUMS)
mv "$DEST.partial" "$DEST"
du -sh "$DEST"
echo "end=$(date -Is)"
