"""Evaluation metrics (plan section 8). Pure functions of residuals, V and Psi.

Notation: r_i = theta_hat_i - mu_i (residual of a model), V_i first-stage covariance,
Psi_d a between-county covariance (Psi_cal, Psi_train or Psi_test), MMT_d the decade
reference, c~(T) = c(T) - c(MMT_d).

Primary
    nll_table           Test NLL overall and by decade; paired differences between models
Secondary
    tau2_curve          tau^2(T) = c~(T)' Psi c~(T)
    heterogeneity_H     coverage-weighted (or uniform) integral of tau^2 over the decade pooled P1-P99
    r2_curve / r2_het   1 - H_model / H_null,  1 - tau2_model(T) / tau2_null(T)
Supplementary
    support_restricted_tau2   at each T only rows whose own [P1, P99] covers T; 1-D ML of tau^2
Diagnostics
    chi2_calibration    m_i = r' (V + Psi)^-1 r should be chi^2_4: mean 4, 5% above the 95% quantile
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

from . import config as C
from .basis import centered_basis, search_grid
from .likelihood import mahalanobis_rows
from .metareg import nll_rows

CHI2_4_95 = float(chi2.ppf(0.95, df=C.DIM))      # 9.4877


# --------------------------------------------------------------------------------------
# Primary: NLL
# --------------------------------------------------------------------------------------
def nll_table(theta, V, decade, mus: dict, psis: dict, reference: str = "m0") -> pd.DataFrame:
    """Mean NLL per county-decade for each model, overall and by decade.

    mus  : {model: (n, 4) predictions};  psis : {model: (5, 4, 4) covariance used for that model}
    Adds the paired difference to ``reference`` (same rows, so the comparison is paired).
    """
    rows = []
    per_row = {m: nll_rows(theta, mus[m], V, psis[m], decade) for m in mus}
    for m, v in per_row.items():
        rows.append({"model": m, "decade": "all", "nll": v.mean(), "delta_vs_ref": (v - per_row[reference]).mean()})
        for d, dec in enumerate(C.DECADES):
            k = decade == d
            rows.append({"model": m, "decade": dec, "nll": v[k].mean(),
                         "delta_vs_ref": (v[k] - per_row[reference][k]).mean()})
    return pd.DataFrame(rows)


def paired_diff_clustered(d, cluster) -> dict:
    """Mean of per-row paired differences d_i (e.g. NLL_i(model A) - NLL_i(model B), same rows) with a
    cluster-robust SE and a 95% CI.

    Clusters = BEA economic areas (EAs): counties of one EA are spatially correlated and all five
    decades of a county are in the same EA. SE uses the CR1 small-sample factor G/(G-1); the CI uses
    t with G-1 degrees of freedom (only 27 EAs in the test set).
    """
    from scipy.stats import t as tdist
    d = np.asarray(d, dtype=float)
    g = pd.factorize(np.asarray(cluster))[0]
    G, N = int(g.max()) + 1, len(d)
    m = d.mean()
    s = np.bincount(g, weights=d - m, minlength=G)            # cluster sums of centred differences
    se = float(np.sqrt(G / (G - 1) * np.sum(s ** 2)) / N)
    q = float(tdist.ppf(0.975, G - 1))
    return {"mean": float(m), "se": se, "ci_lo": m - q * se, "ci_hi": m + q * se, "t": m / se,
            "n_rows": N, "n_clusters": G}


# --------------------------------------------------------------------------------------
# Secondary: heterogeneity curves
# --------------------------------------------------------------------------------------
def tau2_curve(Psi: np.ndarray, mmt: float, T: np.ndarray) -> np.ndarray:
    B = centered_basis(T, mmt)
    return np.einsum("ti,ij,tj->t", B, Psi, B)


def decade_grid_and_weights(coverage: pd.DataFrame, pooled: pd.DataFrame, decade_label: str):
    """0.1 C grid inside the decade pooled P1-P99 and the coverage weights cov_d(T) on it."""
    T = search_grid(pooled.loc[decade_label, "pooled_p01_c"], pooled.loc[decade_label, "pooled_p99_c"])
    cd = coverage[coverage["decade"] == decade_label]
    w = pd.Series(cd["coverage"].to_numpy(), index=cd["temperature_c"].round(1)).reindex(np.round(T, 1)).to_numpy()
    assert not np.isnan(w).any()
    return T, w


def heterogeneity_H(Psi, mmt, T, w=None) -> float:
    """Weighted mean of tau^2(T) over the grid (weights = coverage; uniform if w is None)."""
    t2 = tau2_curve(Psi, mmt, T)
    w = np.ones_like(T) if w is None else w
    return float((t2 * w).sum() / w.sum())


def heterogeneity_by_side(Psi, mmt, T, w=None) -> dict:
    """H over the whole decade grid and separately for the cold side (T < MMT) and the hot side
    (T > MMT). Each is a weighted MEAN of tau^2 over its own part of the grid, so the ratios
    1 - H_model / H_null are comparable across sides. (MMT_d is ~22-26 C, so most of the grid
    and most coverage weight is on the cold side; the overall H is mostly a cold-side number.)"""
    t2 = tau2_curve(Psi, mmt, T)
    w = np.ones_like(T) if w is None else w
    out = {}
    for side, k in (("all", np.ones_like(T, dtype=bool)), ("cold", T < mmt), ("hot", T > mmt)):
        out[side] = float((t2[k] * w[k]).sum() / w[k].sum())
    return out


def r2_curve(Psi_model, Psi_null, mmt, T, w=None) -> float:
    return 1.0 - heterogeneity_H(Psi_model, mmt, T, w) / heterogeneity_H(Psi_null, mmt, T, w)


def r2_het(Psi_model, Psi_null, mmt, T) -> np.ndarray:
    return 1.0 - tau2_curve(Psi_model, mmt, T) / tau2_curve(Psi_null, mmt, T)


# --------------------------------------------------------------------------------------
# Supplementary: support-restricted tau^2(T)
# --------------------------------------------------------------------------------------
def _tau2_1d(e: np.ndarray, s2: np.ndarray) -> float:
    """ML of tau^2 >= 0 in e_i ~ N(0, s2_i + tau^2)."""
    def nll(t2):
        v = s2 + t2
        return 0.5 * np.sum(np.log(v) + e * e / v)
    hi = max(10.0 * np.var(e), 1e-8)
    return float(minimize_scalar(nll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-10 * hi}).x)


def support_restricted_tau2(resid, V, p01, p99, mmt: float, T: np.ndarray, min_n: int = 30) -> pd.DataFrame:
    """For one decade: at each T use only rows with p01 <= T <= p99; returns n(T) and tau^2(T)."""
    out = []
    for t in T:
        k = (p01 <= t) & (p99 >= t)
        n = int(k.sum())
        if n < min_n:
            out.append({"temperature_c": t, "n": n, "tau2": np.nan})
            continue
        c = centered_basis([t], mmt)[0]
        e = resid[k] @ c
        s2 = np.einsum("i,nij,j->n", c, V[k], c)
        out.append({"temperature_c": t, "n": n, "tau2": _tau2_1d(e, s2)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------------------
def chi2_calibration(resid, V, Psi_by_decade, decade) -> dict:
    """Mahalanobis distances under V + Psi: mean (target 4) and share above chi2_4 95% (target 5%)."""
    A = torch.as_tensor(V) + torch.as_tensor(Psi_by_decade)[torch.as_tensor(decade)]
    with torch.no_grad():
        m = mahalanobis_rows(torch.as_tensor(resid), A).numpy()
    return {"mean_m": float(m.mean()), "share_above_95": float((m > CHI2_4_95).mean()), "m": m}
