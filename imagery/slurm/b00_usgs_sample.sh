#!/bin/bash
# temp_remote B0+B1 (one aggregated CPU job, interactive dev via srun):
#   download USGS block-level population density rasters (public), record sha256,
#   unzip into $SCRATCH (temporary), draw patch locations for all counties x decades,
#   and write the pilot task lists.
set -euo pipefail
ROOT="$SCRATCH/temp_remote"
POP="$ROOT/inputs/usgs_pop"
SPEC="$HOME/temp_remote"
mkdir -p "$POP" "$ROOT/work"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} start=$(date -Is)"
source "$HOME/temp_remote/slurm/modules.sh"
source "$TR_ENV/bin/activate"

declare -A URL=(
  [1990]='https://www.sciencebase.gov/catalog/file/get/57753ebee4b07dd077c70868?f=__disk__2d%2F27%2F97%2F2d27970eddc3b57a4ad95a8bbfab44e7eceee6fe'
  [2000]='https://www.sciencebase.gov/catalog/file/get/57753ebee4b07dd077c70868?f=__disk__12%2F2f%2F25%2F122f25cdc9c30d9f89f4259ed18bf074965ad5f0'
  [2010]='https://www.sciencebase.gov/catalog/file/get/57753ebee4b07dd077c70868?f=__disk__f8%2Ffe%2F21%2Ff8fe21dffc325e179720484a3536b01acf17d640'
)
: > "$SPEC/usgs_pop_sha256.tsv"
for y in 1990 2000 2010; do
  z="$POP/pden${y}_block.zip"
  [ -s "$z" ] || curl -sS --fail --retry 3 -o "$z" "${URL[$y]}"
  printf "pden%s_block.zip\t%s\t%s\n" "$y" "$(sha256sum "$z" | cut -d' ' -f1)" "$(stat -c %s "$z")" | tee -a "$SPEC/usgs_pop_sha256.tsv"
  mkdir -p "$POP/$y" && unzip -q -o "$z" -d "$POP/$y"
done
find "$POP" -maxdepth 3 | head -40
du -sh "$POP"

cd "$SPEC/src"
python b01_sample_patches.py
python b02a_make_pilot_tasks.py
echo "end=$(date -Is)"
