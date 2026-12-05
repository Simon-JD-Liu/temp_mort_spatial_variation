"""Matplotlib helpers with one consistent, recessive style.

Rules followed: one y-axis per panel, thin 2 px lines, light grid, legend for >= 2
series, fixed categorical colour order (config.SERIES_COLORS), text in neutral ink.
Figures are saved to config.FIG_DIR with the prefix 'uamr_'.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from . import config as C


def set_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": C.SURFACE, "axes.facecolor": C.SURFACE, "savefig.facecolor": C.SURFACE,
        "axes.edgecolor": C.GRID_COLOR, "axes.labelcolor": C.TEXT_PRIMARY,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": C.TEXT_PRIMARY,
        "axes.labelsize": 10, "axes.grid": True, "grid.color": C.GRID_COLOR, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": C.TEXT_SECONDARY, "ytick.color": C.TEXT_SECONDARY,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
        "lines.linewidth": 2.0, "font.size": 10, "figure.dpi": 110, "savefig.dpi": 200,
    })


def save(fig, name: str, folder=None):
    """Save to <folder>/uamr_<name>.png (default ml_meta/figs) and return the path."""
    folder = C.FIG_DIR if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"uamr_{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def plot_delta_tau2(psi: dict, mmt, grids: dict, singles: dict | None = None, title: str = ""):
    """Explained between-county heterogeneity variance  Δτ²(T) = τ²_M0(T) − τ²_model(T).

    Rows: (1) Δτ²(T) for M1-ridge, M2, M3 (> 0: explained, < 0: residual heterogeneity increased;
    bands = range over the single networks of an ensemble); (2) extra variance explained by M3 relative
    to M1-ridge (solid) and to M2 (dashed) = τ²_ref − τ²_M3; (3) coverage cov_d(T) = share of counties
    whose own P1-P99 contains T. Grey: coverage < 50 %; dotted: MMT_d. No ratios, so nothing is
    unstable near MMT_d (where every τ² is 0 by construction).

    psi     : {model: (5, 4, 4)} with at least 'm0' and 'm3'
    singles : {model: list of (5, 4, 4)} for ensembles (optional)
    grids   : {d: (T, w)} decade grid and coverage weights
    """
    import numpy as np
    from .evaluate import tau2_curve
    models = [m for m in ("m1r", "m2", "m3") if m in psi]
    singles = singles or {}

    def label(m):
        return C.MODEL_LABELS[m] + (" (ens.)" if m in singles else "")

    n_dec = len(grids)
    fig, axes = plt.subplots(3, n_dec, figsize=(17, 9.2), sharex="col",
                             gridspec_kw={"height_ratios": [1.3, 1.0, 0.55]})
    for d in range(n_dec):
        T, w = grids[d]
        ok = w >= 0.5
        lo, hi = T[ok].min(), T[ok].max()
        t0 = tau2_curve(psi["m0"][d], mmt[d], T)
        for ax in axes[:2, d]:
            ax.axvspan(T.min(), lo, color=C.GRID_COLOR, alpha=0.6, lw=0)
            ax.axvspan(hi, T.max(), color=C.GRID_COLOR, alpha=0.6, lw=0)
            ax.axvline(mmt[d], color=C.TEXT_SECONDARY, lw=1, ls=":")
            ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.8)
        ax = axes[0, d]
        for m in models:
            if m in singles:
                dd = np.stack([t0 - tau2_curve(p[d], mmt[d], T) for p in singles[m]])
                ax.fill_between(T, dd.min(axis=0), dd.max(axis=0), color=C.MODEL_COLORS[m], alpha=0.15, lw=0)
            ax.plot(T, t0 - tau2_curve(psi[m][d], mmt[d], T), color=C.MODEL_COLORS[m], label=label(m))
        ax.set_title(C.DECADES[d])
        ax = axes[1, d]
        t3 = tau2_curve(psi["m3"][d], mmt[d], T)
        for ref, ls in (("m1r", "-"), ("m2", "--")):
            if ref in psi:
                ax.plot(T, tau2_curve(psi[ref][d], mmt[d], T) - t3, color=C.MODEL_COLORS["m3"], ls=ls,
                        label=f"M3 minus {C.MODEL_LABELS[ref]}")
        ax = axes[2, d]
        ax.plot(T, 100 * w, color=C.TEXT_SECONDARY, lw=1.5)
        ax.axhline(50, color=C.TEXT_SECONDARY, lw=0.8, ls=":")
        ax.set_ylim(0, 105)
        ax.set_xlabel("temperature (°C)")
    axes[0, 0].set_ylabel("explained variance Δτ²(T)\n(ER %-points²)")
    axes[1, 0].set_ylabel("extra explained by M3\n(ER %-points²)")
    axes[2, 0].set_ylabel("coverage (%)")
    axes[0, 0].legend(loc="lower right")
    axes[1, 0].legend(loc="lower right")
    if title:
        fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return fig


def plot_history(ax, hist, title: str, ylabel: str, logy: bool = False):
    """Training vs validation (dev) data loss against epoch for one run."""
    ax.plot(hist["epoch"], hist["train_loss"], color=C.SERIES_COLORS[0], label="training")
    if "val_loss" in hist and hist["val_loss"].notna().any():
        ax.plot(hist["epoch"], hist["val_loss"], color=C.SERIES_COLORS[1], label="validation (dev)")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.legend()
