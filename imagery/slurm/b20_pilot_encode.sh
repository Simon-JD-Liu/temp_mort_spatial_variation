#!/bin/bash
# temp_remote B pilot: GPU encoding of the staged pilot patches + technical checks.
# Usage: srun -p dev -G 1 -c 2 --mem=8G -t 01:30:00 bash b20_pilot_encode.sh
set -euo pipefail
ROOT="$SCRATCH/temp_remote"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 || nvidia-smi -L
mkdir -p "$ROOT/work/emb_pilot"
# GPU utilisation trace for the benchmark (stops with this job)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > "$ROOT/work/emb_pilot/gpu_util.csv" 2>&1 &
SMI=$!
cd "$HOME/temp_remote/src"
python b03_encode_patches.py --run pilot --variants T1_fp16,T3_fp16 --fp32-subset 512 --batch 32
kill $SMI 2>/dev/null || true
python b04_pilot_checks.py
echo "end=$(date -Is)"
