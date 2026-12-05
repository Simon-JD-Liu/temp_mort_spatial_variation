#!/bin/bash
# temp_remote: build the project venv at $TR_ENV (env_v2) on top of the Sherlock modules.
# Same package set and constraints as a00_net_env.sbatch; weights are NOT re-downloaded.
set -euo pipefail
source "$HOME/temp_remote/slurm/modules.sh"
SPEC="$HOME/temp_remote/env"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is) env=$TR_ENV"
if [ -e "$TR_ENV" ]; then echo "exists, not overwriting: $TR_ENV"; exit 2; fi
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"
python3 -m venv --system-site-packages "$TR_ENV"
source "$TR_ENV/bin/activate"
python -m pip install --upgrade pip
printf "numpy==1.26.3\ntorch==2.4.1\ntorchvision==0.19.1\ntimm==1.0.12\n" > "$SCRATCH/temp_remote/cache/constraints.txt"
python -m pip install --only-binary=:all: -c "$SCRATCH/temp_remote/cache/constraints.txt" \
    earthengine-api einops huggingface_hub rasterio geopandas pyogrio shapely pyproj
python -m pip freeze --local > "$SPEC/requirements.lock.txt"
{ cat "$HOME/temp_remote/slurm/modules.sh"; python -V; } > "$SPEC/env_spec.txt"
ls "$TR_ENV/lib/python3.12/site-packages" | grep -i -E "^(torch|torchvision|timm|nvidia|triton)" && { echo "torch stack leaked into venv"; exit 3; } || true
python -c "import torch, torchvision, timm, ee, rasterio, geopandas; print('torch', torch.__version__, '| tv', torchvision.__version__, '| timm', timm.__version__, '| ee', ee.__version__, '| rasterio', rasterio.__version__)"
cd "$SCRATCH/temp_remote/weights" && python -c "import prithvi_mae; print('prithvi_mae import OK')"
echo "end=$(date -Is)"
