#!/usr/bin/env python
"""Re-draw figs/uamr_test_paired_nll.png from the SAVED summary tables only (no test data are read;
the test set stays evaluated once). Same content as figure 1 of 05_test_evaluation.ipynb; the only
change is the legend position (it overlapped the last row in the original).

usage:  python redraw_test_paired_nll.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from uamr import config as C, plots

plots.set_style()
L = C.MODEL_LABELS
test = pd.read_csv(C.FIG_DIR / "uamr_test_paired_ea.csv")
dev = pd.read_csv(C.FIG_DIR / "uamr_dev_final_paired_ea.csv")
dev = dev[dev.psi == "Psi_cal"][["pair", "decade", "mean", "ci_lo", "ci_hi"]].rename(
    columns={"mean": "dev_mean", "ci_lo": "dev_ci_lo", "ci_hi": "dev_ci_hi"})
main = test[test.psi == "Psi_cal"].merge(dev, on=["pair", "decade"], how="left")

pp = main[main.decade == "all"].iloc[::-1].reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
y = np.arange(len(pp))
ax.hlines(y + 0.15, pp.ci_lo, pp.ci_hi, color=C.TEXT_PRIMARY, lw=2)
ax.plot(pp["mean"], y + 0.15, "o", color=C.TEXT_PRIMARY, ms=7, label="test set (EA-clustered 95% CI, 27 EAs)")
ax.hlines(y - 0.15, pp.dev_ci_lo, pp.dev_ci_hi, color=C.TEXT_SECONDARY, lw=1.5)
ax.plot(pp["dev_mean"], y - 0.15, "o", mfc=C.SURFACE, mec=C.TEXT_SECONDARY, ms=7,
        label="development pool OOF (150 EAs)")
ax.axvline(0, color=C.TEXT_SECONDARY, lw=0.8)
ax.set_yticks(y, pp["pair"])
ax.set_xlabel("difference in mean NLL per county-decade (negative = first model better)")
ax.set_title("Paired NLL differences, all decades")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax = axes[1]
for j, (a, b, marker) in enumerate((("m3", "m0", "o"), ("m3", "m1r", "s"))):
    pair = f"{L[a]} - {L[b]}"
    s = main[(main.pair == pair) & (main.decade != "all")].set_index("decade").loc[list(C.DECADES)]
    x = np.arange(len(C.DECADES)) + (j - 0.5) * 0.25
    col = C.MODEL_COLORS["m3"] if j == 0 else C.MODEL_COLORS["m1r"]
    ax.vlines(x, s.ci_lo, s.ci_hi, color=col, lw=2)
    ax.plot(x, s["mean"], marker, color=col, ms=7, label=pair)
ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.8)
ax.set_xticks(np.arange(len(C.DECADES)), C.DECADES)
ax.set_ylabel("difference in mean NLL")
ax.set_title("Test set by decade (EA-clustered 95% CI)")
ax.legend(loc="lower left")
fig.tight_layout()
print("saved:", plots.save(fig, "test_paired_nll"))
