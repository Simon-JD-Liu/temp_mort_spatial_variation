#!/bin/bash
# Run by the USER, interactively, on a Sherlock login node (light configuration step).
# Opens the Earth Engine OAuth flow; the client stores the token in its own
# protected location under $HOME (~/.config/earthengine/). Nothing is printed by this
# script about the credential itself.
set -euo pipefail
source "$HOME/temp_remote/slurm/modules.sh" >/dev/null 2>&1; ENV="$TR_ENV"
if [ ! -x "$ENV/bin/earthengine" ]; then
  echo "Environment not ready yet ($ENV/bin/earthengine missing)."; exit 1
fi
source "$HOME/temp_remote/slurm/modules.sh" >/dev/null 2>&1
source "$ENV/bin/activate"
# Least privilege: request ONLY the Earth Engine scope (the client's default list also
# asks for Google Drive, all of Cloud Platform and full Cloud Storage control).
earthengine authenticate --auth_mode=notebook --force --scopes https://www.googleapis.com/auth/earthengine
earthengine set_project YOUR-GEE-PROJECT-ID
python - <<'PY'
import ee
ee.Initialize(project="YOUR-GEE-PROJECT-ID")
print("Earth Engine OK:", ee.String("hello").getInfo())
n = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterDate("1995-06-01", "1995-06-02").size().getInfo()
print("Landsat 5 catalogue reachable, scenes on 1995-06-01:", n)
PY
