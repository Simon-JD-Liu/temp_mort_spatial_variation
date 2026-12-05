#!/bin/bash
# temp_remote phase A (one aggregated CPU job, per Sherlock rule 10):
#   1. outbound connectivity check from a compute node (HTTP codes + timings only)
#   2. isolated venv in $SCRATCH/temp_remote/env on top of Sherlock modules
#      (location explicitly requested by the project rules; purged after 90 days
#       without modification -> lockfile kept in $HOME/temp_remote/env)
#   3. pinned Prithvi-EO-1.0-100M files + sha256
#   4. encoder load check and CPU throughput benchmark on random input (no data)
# Submit from $SCRATCH/temp_remote/logs:  sbatch $HOME/temp_remote/slurm/a00_net_env.sbatch
#SBATCH --job-name=tr_a00_netenv
#SBATCH --partition=dev
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out

set -euo pipefail
ROOT="$SCRATCH/temp_remote"
ENV="$ROOT/env"
SPEC="$HOME/temp_remote/env"
W="$ROOT/weights"
PRITHVI_REV="f3a9ea7a1723621b0aeceb4de993093704d712c5"
export PIP_CACHE_DIR="$ROOT/cache/pip" XDG_CACHE_HOME="$ROOT/cache/xdg" HF_HOME="$ROOT/cache/hf"
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$HF_HOME" "$SPEC" "$W"
echo "host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"

echo "== 1. connectivity"
urls=(
  https://pypi.org/simple/pip/
  https://files.pythonhosted.org/
  https://huggingface.co/api/models/ibm-nasa-geospatial/Prithvi-EO-1.0-100M
  'https://earthengine.googleapis.com/$discovery/rest?version=v1'
  'https://earthengine-highvolume.googleapis.com/$discovery/rest?version=v1'
  https://oauth2.googleapis.com/
  'https://www.sciencebase.gov/catalog/item/57753ebee4b07dd077c70868?format=json'
)
for u in "${urls[@]}"; do
  echo "$(curl -sS -o /dev/null --max-time 20 -w '%{http_code} %{time_total}s' "$u" 2>&1)  $u"
done

echo "== 2. environment"
source "$HOME/temp_remote/slurm/modules.sh"
ml list 2>&1
if [ -e "$ENV" ]; then echo "ENV already exists, not overwriting: $ENV"; exit 2; fi
python3 -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"
python -m pip install --upgrade pip
# Sherlock runs CentOS 7 (glibc 2.17): allow binary wheels only, so pip picks versions
# with manylinux2014 wheels instead of compiling; keep the module's numpy.
printf "numpy==1.26.3\ntorch==2.4.1\ntorchvision==0.19.1\ntimm==1.0.12\n" > "$ROOT/cache/constraints.txt"
python -m pip install --only-binary=:all: -c "$ROOT/cache/constraints.txt" \
    earthengine-api einops huggingface_hub rasterio geopandas pyogrio shapely pyproj
python -m pip freeze --local > "$SPEC/requirements.lock.txt"
{ cat "$HOME/temp_remote/slurm/modules.sh"; python -V; } > "$SPEC/env_spec.txt"
ls "$ENV/lib/python3.12/site-packages" | grep -i -E "^(torch|torchvision|timm|nvidia|triton)" && { echo "torch stack leaked into venv"; exit 3; } || true
python -c "import torch, ee, rasterio, geopandas, timm, numpy, pandas, pyarrow; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| ee', ee.__version__, '| rasterio', rasterio.__version__, '| numpy', numpy.__version__)"
earthengine authenticate --help 2>&1 | head -30 || true

echo "== 3. Prithvi files (revision $PRITHVI_REV)"
python - <<PY
from huggingface_hub import hf_hub_download
import hashlib, pathlib
rev, out = "$PRITHVI_REV", pathlib.Path("$W")
rows = []
for f in ["Prithvi_EO_V1_100M.pt", "config.json", "prithvi_mae.py"]:
    p = pathlib.Path(hf_hub_download("ibm-nasa-geospatial/Prithvi-EO-1.0-100M", f, revision=rev, local_dir=out))
    rows.append(f"{f}\t{rev}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\t{p.stat().st_size}")
    print(rows[-1])
pathlib.Path("$SPEC/prithvi_files.tsv").write_text("file\trevision\tsha256\tbytes\n" + "\n".join(rows) + "\n")
PY

echo "== 4. encoder load + CPU benchmark (random input)"
cd "$W"
python - <<'PY'
import json, time, torch
from prithvi_mae import PrithviMAE
torch.set_num_threads(int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", "2")))
cfg = json.load(open("config.json"))["pretrained_cfg"]
keys = ["img_size", "patch_size", "in_chans", "embed_dim", "depth", "num_heads",
        "decoder_embed_dim", "decoder_depth", "decoder_num_heads", "mlp_ratio"]
sd_full = torch.load("Prithvi_EO_V1_100M.pt", map_location="cpu", weights_only=True)
sd = {k: v for k, v in sd_full.items() if "pos_embed" not in k}
for T in (1, 3):
    m = PrithviMAE(num_frames=T, **{k: cfg[k] for k in keys})
    missing, unexpected = m.load_state_dict(sd, strict=False)
    enc = m.encoder.eval()
    n_enc = sum(p.numel() for p in enc.parameters())
    print(f"T={T}: encoder params {n_enc/1e6:.1f}M; missing={missing}; unexpected={unexpected}")
    x = torch.randn(8, 6, T, 224, 224)
    with torch.no_grad():
        enc.forward_features(x)
        t0 = time.time()
        for _ in range(3):
            f = enc.forward_features(x)[-1]
        dt = (time.time() - t0) / 3
    pooled = f[:, 1:, :].mean(1)
    print(f"  CPU({torch.get_num_threads()} thr) bs=8: {8/dt:.2f} patches/s; tokens {tuple(f.shape)} -> pooled {tuple(pooled.shape)}")
PY
du -sh "$ENV" "$W" "$ROOT/cache" 2>/dev/null
echo "end=$(date -Is)"
