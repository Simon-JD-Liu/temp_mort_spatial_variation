#!/usr/bin/env python
"""Main figure of the remote-sensing round, drawn from the SAVED summary tables only.

Left : extra share of the between-county curve variance explained when Landsat-Prithvi features
       are added (dH_share, % of the M0 heterogeneity), cold side / hot side / whole curve, for the
       two pairings, with 95% EA-cluster bootstrap intervals.
Right: paired difference in predictive NLL per county-decade (imagery arm minus tabular arm) by
       decade and overall, with 95% EA-clustered intervals; below zero = imagery helps.
Output: ml_meta/images/figs/rs_main_gain.png
Run: /opt/miniconda3/envs/uamr/bin/python -I rs_03_figure.py [--allrows]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rs_common as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--allrows", action="store_true")
tag = "_allrows" if ap.parse_args().allrows else ""
sm = pd.read_csv(R.OUT_DIR / f"rs_summary{tag}.csv")
pe = pd.read_csv(R.OUT_DIR / f"rs_paired_ea{tag}.csv")
PAIR = {"climate_rs": ("climate", "Climate (8) + imagery vs climate (8)", "#2f6fb0"),
        "all_rs": ("all", "All 43 + imagery vs all 43", "#c0502a")}
SIDES = [("cold", "Cold side"), ("hot", "Hot side"), ("all", "Whole curve")]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
for j, (arm, (base, label, col)) in enumerate(PAIR.items()):
    r = sm[sm.model == arm]
    if r.empty:
        continue
    r = r.iloc[0]
    xs = [i + (j - 0.5) * 0.3 for i in range(len(SIDES))]
    ys = [100 * r[f"dH_share_{s}"] for s, _ in SIDES]
    lo = [100 * r[f"dH_share_{s}_lo"] for s, _ in SIDES]
    hi = [100 * r[f"dH_share_{s}_hi"] for s, _ in SIDES]
    a1.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]],
                fmt="o", color=col, capsize=4, label=label)
    d = pe[(pe.a == arm) & (pe.b == base)].set_index("decade")
    order = ["1990s", "2000s", "2010s", "all"]
    x2 = [i + (j - 0.5) * 0.3 for i in range(len(order))]
    m = d.loc[order, "mean"]
    a2.errorbar(x2, m, yerr=[m - d.loc[order, "ci_lo"], d.loc[order, "ci_hi"] - m], fmt="o", color=col, capsize=4, label=label)
a1.axhline(0, color="0.5", lw=0.8)
a1.set_xticks(range(len(SIDES)), [s for _, s in SIDES])
a1.set_ylabel("Extra between-county variance explained\nby imagery (% of M0 heterogeneity)")
a1.set_title("How much more heterogeneity imagery explains", loc="left")
a2.axhline(0, color="0.5", lw=0.8)
a2.set_xticks(range(4), ["1990s", "2000s", "2010s", "All three\ndecades"])
a2.set_ylabel("NLL difference per county-decade\n(imagery arm - tabular arm; < 0 = imagery better)")
a2.set_title("Out-of-region predictive fit", loc="left")
fig.subplots_adjust(wspace=0.38)
h, l = a1.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False)
fig.suptitle("Adding frozen Landsat-Prithvi features to M3: development-pool spatial OOF, 1990s-2010s, 95% EA intervals",
             y=1.10, fontsize=11)
R.FIG_DIR.mkdir(parents=True, exist_ok=True)
out = R.FIG_DIR / f"rs_main_gain{tag}.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
