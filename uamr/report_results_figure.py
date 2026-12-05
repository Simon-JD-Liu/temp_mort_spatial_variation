#!/usr/bin/env python
"""Milestone results figure, drawn from the SAVED test summary tables only.

No test predictions are read and notebook 05 is not re-run, so the test set stays evaluated once.
Inputs : figs/uamr_test_paired_ea.csv  (paired NLL differences, Psi_cal, EA-clustered CR1, t26)
         figs/uamr_test_r2_curve.csv   (R2_curve vs M0, coverage weights, whole temperature range)
Outputs: ml_meta/report/uamr_milestone_summary.{pdf,png}       panel (b) = R2_curve by decade (main)
         ml_meta/report/uamr_milestone_summary_bars.{pdf,png}  panel (b) = mean over decades (bars)

Drawn at the NeurIPS text width (5.5 in), so font sizes are the printed sizes.
usage:  python report_results_figure.py
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from uamr import config as C, plots

OUT = C.ML_META / "report"
MODELS = ("m3", "m1r", "m2")                      # order used in both panels
NAME = {"m3": "M3 UA-MLP", "m1r": "M1-ridge", "m2": "M2 MLP"}
MARKER = {"m3": "o", "m1r": "s", "m2": "^"}
DODGE = {"m3": 0.08, "m1r": -0.08, "m2": 0.0}    # M3 and M1-ridge coincide in the 2000s/2010s
# panel (a): (pair in the csv, row label, colour of the first model, group)
ROWS = [("M3 UA-MLP - M1 ridge", "M3 − M1-ridge", "m3", 0),
        ("M3 UA-MLP - M0 null", "M3 − M0", "m3", 1),
        ("M1 ridge - M0 null", "M1-ridge − M0", "m1r", 1),
        ("M2 MLP - M0 null", "M2 − M0", "m2", 1)]
HEADERS = {0: "Head-to-head", 1: "Relative to the null model M0"}


def fmt(v: float) -> str:
    return f"{v:+.3f}".replace("-", "−")


def pct(v: float) -> str:
    return f"{v:.1f}%".replace("-", "−")


# ---------------------------------------------------------------- data (saved summaries only)
paired = pd.read_csv(C.FIG_DIR / "uamr_test_paired_ea.csv")
paired = paired[(paired.psi == "Psi_cal") & (paired.decade == "all")].set_index("pair")
assert set(r[0] for r in ROWS) <= set(paired.index)
assert (paired.n_clusters == 27).all() and (paired.n_rows == 2355).all()

r2 = pd.read_csv(C.FIG_DIR / "uamr_test_r2_curve.csv")
r2 = r2[(r2.weights == "coverage") & (r2.side == "all") & r2.model.isin(MODELS)]
r2 = 100 * r2.pivot(index="model", columns="decade", values="R2_vs_m0")[list(C.DECADES)]
r2_mean = r2.mean(axis=1)
print("test R2_curve (%) by decade:\n", r2.round(1), "\nmean:\n", r2_mean.round(1))
print(paired.loc[[r[0] for r in ROWS], ["mean", "ci_lo", "ci_hi"]].round(4))

# ---------------------------------------------------------------- style
plots.set_style()
mpl.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "lines.linewidth": 1.5, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 0,
                     "pdf.fonttype": 42, "savefig.dpi": 300})


def panel_a(fig, rect):
    ax = fig.add_axes(rect)
    y = np.array([4.0, 2.4, 1.4, 0.4])
    for yi, (pair, label, m, _) in zip(y, ROWS):
        p = paired.loc[pair]
        ax.hlines(yi, p.ci_lo, p.ci_hi, color=C.MODEL_COLORS[m], lw=2.2, capstyle="round")
        ax.plot(p["mean"], yi, "o", color=C.MODEL_COLORS[m], ms=5.5, mec=C.SURFACE, mew=0.8, zorder=3)
        ax.text(1.04, yi, f"{fmt(p['mean'])} [{fmt(p.ci_lo)}, {fmt(p.ci_hi)}]",
                transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
                va="center", ha="left", color=C.TEXT_PRIMARY, fontsize=6.8)
    ax.axvline(0, color=C.TEXT_SECONDARY, lw=0.8, ls="--", zorder=1)
    ax.axhline(3.2, color=C.GRID_COLOR, lw=0.6)                       # separates the two groups
    head = mtransforms.blended_transform_factory(fig.transFigure, ax.transData)
    for g, yh in ((0, 4.62), (1, 3.02)):
        ax.text(0.012, yh, HEADERS[g], transform=head, ha="left", va="center",
                fontsize=6.8, style="italic", color=C.TEXT_SECONDARY)
    ax.text(1.04, 4.62, "mean [95% CI]",
            transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
            ha="left", va="center", fontsize=6.8, style="italic", color=C.TEXT_SECONDARY)
    ax.set_yticks(y, [r[1] for r in ROWS])
    ax.tick_params(axis="y", labelcolor=C.TEXT_PRIMARY)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(0, 4.9)
    ax.set_xlim(-0.075, 0.042)
    ax.set_xticks([-0.06, -0.03, 0, 0.03])
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.2f}".replace("-", "−")))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in mean test NLL per county-decade\n(negative favours the first model)")
    ax.set_title("(a) Held-out predictive performance", loc="left", x=-0.62)
    return ax


def panel_b_decades(fig, rect):
    ax = fig.add_axes(rect)
    x = np.arange(len(C.DECADES))
    ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.8)
    for m in MODELS[::-1]:                                              # M3 drawn on top
        ax.plot(x + DODGE[m], r2.loc[m], marker=MARKER[m], color=C.MODEL_COLORS[m], ms=4.5, lw=1.4,
                mec=C.SURFACE, mew=0.6,
                label=f"{NAME[m]}  (mean {pct(r2_mean[m])})")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper left", bbox_to_anchor=(-0.05, -0.13), ncol=1,
              handlelength=1.8, borderaxespad=0, labelspacing=0.25)
    ax.set_xticks(x, C.DECADES, fontsize=6.5)
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.set_ylim(-36, 44)
    ax.set_yticks([-30, -15, 0, 15, 30])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"Test $R^2_{\mathrm{curve}}$ (%)")
    ax.set_title("(b) Explained heterogeneity", loc="left", x=-0.3)
    return ax


def panel_b_bars(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    x = np.arange(len(MODELS))
    v = r2_mean.loc[list(MODELS)].to_numpy()
    ax.bar(x, v, width=0.6, color=[C.MODEL_COLORS[m] for m in MODELS], edgecolor=C.SURFACE, lw=1)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + (1.0 if vi >= 0 else -1.0), pct(vi),
                ha="center", va="bottom" if vi >= 0 else "top", fontsize=7.5, fontweight="bold",
                color=C.TEXT_PRIMARY)
    ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.8)
    ax.set_xticks(x, [NAME[m] for m in MODELS])
    ax.set_ylim(-12, 17)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(r"Mean test $R^2_{\mathrm{curve}}$ (%)")
    ax.set_title("(b) Explained heterogeneity", loc="left", x=-0.3)
    return ax


OUT.mkdir(parents=True, exist_ok=True)
RECT_A = [0.15, 0.27, 0.23, 0.6]       # leaves a value column to the right of panel (a)
RECT_B = [0.725, 0.27, 0.265, 0.6]
for suffix, panel_b in (("", panel_b_decades), ("_bars", panel_b_bars)):
    fig = plt.figure(figsize=(5.5, 2.45))
    panel_a(fig, RECT_A)
    panel_b(fig, RECT_B)
    for ext in ("pdf", "png"):
        path = OUT / f"uamr_milestone_summary{suffix}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        print("saved:", path)
    plt.close(fig)
