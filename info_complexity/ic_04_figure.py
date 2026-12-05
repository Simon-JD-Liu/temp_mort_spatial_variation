#!/usr/bin/env python
"""Summary figure of the 3 x 3 matrix from the saved tables (ic_summary.csv): held-out Delta NLL vs M0
with 95% EA-clustered CIs, and R2_curve (mean over decades; M3 whiskers = the 5 single networks).
Output: ml_meta/figs/uamr_ic_matrix_summary.png
Run: /opt/miniconda3/envs/uamr/bin/python -I ic_04_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ic_common as I  # noqa: E402
from ic_common import C  # noqa: E402
from uamr import plots  # noqa: E402

FAMILY = {"ridge": "M1-ridge", "spline": "M1-spline-ridge", "m3": "M3 (2×64 MLP)"}
COLOR = {"ridge": "#1baf7a", "spline": "#eb6834", "m3": "#6250d6"}       # validated: all checks pass
SET_LABEL = {"climate": "Climate only\n(8 covariates)", "nonclimate": "Non-climate only\n(35 covariates)",
             "all": "All\n(43 covariates)"}

plots.set_style()
sm = pd.read_csv(I.OUT_DIR / "ic_summary.csv").set_index("model")
x = np.arange(len(I.INPUT_SETS))
off = {m: (i - 1) * 0.26 for i, m in enumerate(FAMILY)}

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
ax = axes[0]
for m in FAMILY:
    r = sm.loc[[f"{m}_{s}" for s in I.INPUT_SETS]]
    ax.errorbar(x + off[m], r["dnll"], yerr=[r["dnll"] - r["dnll_lo"], r["dnll_hi"] - r["dnll"]], fmt="o",
                ms=8, color=COLOR[m], mec=C.SURFACE, mew=1.5, elinewidth=2, capsize=0, label=FAMILY[m])
    for xi, v in zip(x + off[m], r["dnll"]):
        ax.annotate(f"{v:.3f}", (xi, v), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=C.TEXT_SECONDARY)
ax.axhline(0, color=C.TEXT_SECONDARY, lw=1, ls="--")
ax.annotate("M0 (no covariates)", (x[-1] + 0.45, 0), xytext=(0, 4), textcoords="offset points", ha="right",
            fontsize=8, color=C.TEXT_SECONDARY)
ax.set_xticks(x, [SET_LABEL[s] for s in I.INPUT_SETS])
ax.set_xlim(-0.55, len(x) - 0.45)
ax.set_ylabel("held-out NLL minus M0, per county-decade\n(lower = better; bars = 95% CI, EA-clustered)")
ax.set_title("Primary: out-of-fold likelihood gain over M0")

ax = axes[1]
w = 0.26
for m in FAMILY:
    r = sm.loc[[f"{m}_{s}" for s in I.INPUT_SETS]]
    v = 100 * r["R2_all"].to_numpy()
    ax.bar(x + off[m], v, width=w, color=COLOR[m], edgecolor=C.SURFACE, lw=2, label=FAMILY[m])
    if m == "m3":
        ax.vlines(x + off[m], 100 * r["R2_single_min"], 100 * r["R2_single_max"], color=C.TEXT_PRIMARY, lw=1.2)
    for xi, vi in zip(x + off[m], v):
        top = vi if m != "m3" else max(vi, 100 * r.loc[f"m3_{I.INPUT_SETS[int(round(xi))]}", "R2_single_max"])
        ax.annotate(f"{vi:.1f}", (xi, max(top, 0)), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8, color=C.TEXT_SECONDARY)
ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.8)
ax.set_xticks(x, [SET_LABEL[s] for s in I.INPUT_SETS])
ax.set_ylabel("R²_curve vs M0 (%), mean of 5 decades")
ax.set_title("Secondary: share of between-county curve variance explained\n(M3 whisker = range of 5 single networks)")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
fig.suptitle("Information source × model complexity — development pool, spatial 5-fold out-of-fold (test set not used)",
             y=1.11)
fig.tight_layout()
print("saved:", plots.save(fig, "ic_matrix_summary"))
