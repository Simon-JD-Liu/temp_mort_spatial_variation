#!/bin/bash
# temp_remote FULL extraction, step 2: GPU encoding of all staged shards, then the Oak release.
# Submitted with --dependency=afterok:<b31 job id>. NOT before the user approves the full run.
# The finalize step (CPU, ~minutes) runs inside this job to avoid a separate <10-min job.
#SBATCH --job-name=tr_b32_encode
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
VARIANT="${VARIANT:-T1_fp16}"        # chosen from the pilot checks
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is) variant=$VARIANT"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$HOME/temp_remote/src"
python b03_encode_patches.py --run full --extra-stage pilot --variants "$VARIANT" --batch 128
python b05_finalize.py --run full --release full_v1 --variant "$VARIANT" --write-patch-f16
echo "end=$(date -Is)"
