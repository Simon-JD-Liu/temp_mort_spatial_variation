"""Temperature basis, ER curves, MMT search and the curve metric G_i.

Basis (identical in every county and decade):
    c(T) = (z, z^2, z^3, z^4),   z = (T - 15) / 10
Curve relative to a reference temperature T_ref (the decade MMT):
    ER(T) = [c(T) - c(T_ref)]' theta
The 15 C centring is only numerical; every reported curve uses the MMT reference.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def zscale(T):
    return (np.asarray(T, dtype=float) - C.T_CENTER) / C.T_SCALE


def poly_basis(T) -> np.ndarray:
    """c(T) for an array of temperatures -> (len(T), 4)."""
    z = zscale(T)
    return np.stack([z, z**2, z**3, z**4], axis=-1)


def centered_basis(T, t_ref: float) -> np.ndarray:
    """c(T) - c(T_ref) -> (len(T), 4)."""
    return poly_basis(T) - poly_basis(np.array([t_ref]))[0]


def er_curve(theta: np.ndarray, T, t_ref: float) -> np.ndarray:
    """ER curves for one or many coefficient vectors. theta (4,) or (n, 4) -> (len(T),) or (n, len(T))."""
    B = centered_basis(T, t_ref)
    return np.asarray(theta) @ B.T


def search_grid(lo: float, hi: float, step: float = 0.1) -> np.ndarray:
    """0.1 C grid inside [lo, hi] (rounded inwards to the step)."""
    start = np.ceil(lo / step - 1e-9) * step
    stop = np.floor(hi / step + 1e-9) * step
    return np.round(np.arange(start, stop + step / 2, step), 6)


def mmt_of(theta: np.ndarray, lo: float, hi: float) -> float:
    """Minimum of c(T)' theta on the 0.1 C grid inside [lo, hi] (the pooled P1-P99)."""
    T = search_grid(lo, hi)
    return float(T[np.argmin(poly_basis(T) @ theta)])


def curve_metric(p01: np.ndarray, p99: np.ndarray, t_ref: np.ndarray) -> np.ndarray:
    """County-specific curve metric G_i (n, 4, 4), computed analytically.

        G_i = 1/(P99_i - P1_i) * integral_{P1_i}^{P99_i} c~(T) c~(T)' dT,  c~ = c(T) - c(T_ref,i)

    so that r' G_i r is the MEAN squared ER-curve error over the county's own support
    (every county gets equal weight, whatever the width of its range).
    With z = (T-15)/10 the (j, k) entry (j, k = 1..4) is
        [F(z_b) - F(z_a)] / (z_b - z_a),
        F(z) = z^(j+k+1)/(j+k+1) - z0^k z^(j+1)/(j+1) - z0^j z^(k+1)/(k+1) + z0^(j+k) z.
    """
    za, zb, z0 = zscale(p01), zscale(p99), zscale(t_ref)
    za, zb, z0 = np.broadcast_arrays(za, zb, z0)
    n = za.shape[0]
    G = np.empty((n, 4, 4))

    def F(z, j, k):
        return (z ** (j + k + 1) / (j + k + 1) - z0**k * z ** (j + 1) / (j + 1)
                - z0**j * z ** (k + 1) / (k + 1) + z0 ** (j + k) * z)

    for j in range(1, 5):
        for k in range(j, 5):
            val = (F(zb, j, k) - F(za, j, k)) / (zb - za)
            G[:, j - 1, k - 1] = val
            G[:, k - 1, j - 1] = val
    return G
