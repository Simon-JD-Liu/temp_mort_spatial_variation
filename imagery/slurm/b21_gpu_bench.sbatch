#!/bin/bash
# temp_remote: GPU throughput benchmark of the frozen Prithvi encoder on the first
# staged pilot shards (reads local staging only; no network I/O while holding the GPU).
# Submit from $SCRATCH/temp_remote/logs:  sbatch $HOME/temp_remote/slurm/b21_gpu_bench.sbatch
#SBATCH --job-name=tr_b21_gpubench
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
set -euo pipefail
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OUT="$SCRATCH/temp_remote/work/emb_pilot_gpubench"
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 5 > "$OUT/gpu_util.csv" 2>&1 &
SMI=$!
cd "$HOME/temp_remote/src"
for B in 64 128; do
  python b03_encode_patches.py --run pilot --out-tag "_gpubench_b$B" --max-shards 16 \
         --variants T1_fp16,T3_fp16 --fp32-subset 256 --batch $B
done
kill $SMI 2>/dev/null || true
echo "end=$(date -Is)"
