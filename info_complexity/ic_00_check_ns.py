"""Check: ic_common.NaturalSpline reproduces R splines::ns(x, df = 3) incl. linear extrapolation.

Uses synthetic data plus three real covariate shapes (a skewed share with a mass at 0, a log-scale
level, an integer-like count). Run:  /opt/miniconda3/envs/uamr/bin/python -I ic_00_check_ns.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ic_common import NaturalSpline  # noqa: E402

rng = np.random.default_rng(1)
cases = {
    "normal": rng.normal(size=400),
    "share_with_zeros": np.where(rng.random(400) < 0.25, 0.0, rng.beta(0.6, 8, 400)),
    "lognormal_log": np.log(rng.lognormal(10, 1.2, 400)),
    "count_like": np.round(rng.gamma(2, 3, 400), 1),
}
tmp = Path(tempfile.mkdtemp())
worst = 0.0
for name, x in cases.items():
    lo, hi = x.min(), x.max()
    xnew = np.r_[x[:50], lo - 0.3 * (hi - lo), lo - 1e-3, hi, hi + 0.5 * (hi - lo), np.median(x)]
    pd.DataFrame({"x": x}).to_csv(tmp / "train.csv", index=False)
    pd.DataFrame({"x": xnew}).to_csv(tmp / "new.csv", index=False)
    r = f"""
    library(splines)
    x <- read.csv('{tmp / "train.csv"}')$x; xn <- read.csv('{tmp / "new.csv"}')$x
    b <- ns(x, df = 3)
    write.csv(predict(b, xn), '{tmp / "r.csv"}', row.names = FALSE)
    """
    subprocess.run(["Rscript", "-e", r], check=True, capture_output=True)
    ref = pd.read_csv(tmp / "r.csv").to_numpy()
    got = NaturalSpline().fit(x).transform(xnew)
    err = float(np.abs(got - ref).max())
    worst = max(worst, err)
    print(f"{name:18s} max |python - R| = {err:.2e}   (basis range {ref.min():.3f} .. {ref.max():.3f})")
assert worst < 1e-10, worst
print("OK: NaturalSpline == R splines::ns (df = 3), inside and outside the boundary knots")
