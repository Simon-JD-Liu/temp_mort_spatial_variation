"""Losses and the decade-specific between-county covariance Psi_d.

Uncertainty-aware loss (Models 0, 1, 3) - multivariate Gaussian negative log-likelihood
    NLL_i = 1/2 [ r_i' (V_i + Psi_d(i))^-1 r_i + log|V_i + Psi_d(i)| + 4 log(2 pi) ]
with r_i = theta_hat_i - mu_i. Training uses the mean over rows.

Unweighted loss (Model 2) - mean squared ER-curve error over each county's own support
    MSE_i = r_i' G_i r_i          (G_i from basis.curve_metric; ignores V_i)

All functions take torch tensors (float64) and are batched over rows.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

LOG2PI = math.log(2.0 * math.pi)


def gaussian_nll_rows(r: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Per-row NLL of r ~ N(0, A).  r: (n, p), A: (n, p, p) SPD  ->  (n,)."""
    L = torch.linalg.cholesky(A)
    z = torch.linalg.solve_triangular(L, r.unsqueeze(-1), upper=False).squeeze(-1)
    quad = (z * z).sum(-1)                                    # r' A^-1 r
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    return 0.5 * (quad + logdet + r.shape[-1] * LOG2PI)


def mahalanobis_rows(r: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """r' A^-1 r per row (used for the chi-square calibration check)."""
    L = torch.linalg.cholesky(A)
    z = torch.linalg.solve_triangular(L, r.unsqueeze(-1), upper=False).squeeze(-1)
    return (z * z).sum(-1)


def curve_mse_rows(r: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Per-row r' G r  (n,)."""
    return torch.einsum("ni,nij,nj->n", r, G, r)


class PsiByDecade(nn.Module):
    """Psi_d (d = 0..n_decades-1), always positive definite, scale-free parametrisation:

        Psi_d = D_d^1/2  Lt_d Lt_d'  D_d^1/2 ,   Lt_d lower triangular, diag(Lt_d) = exp(log_diag)

    D_d is a FIXED buffer = diag of the initial Psi_d, so the free parameters (Lt_d) are
    O(1) and dimensionless. This matters for Adam, whose step size is ~lr in parameter
    units: a step now means a ~lr RELATIVE change of Psi instead of an absolute change
    in ER units (which would leave Psi essentially frozen). It also conditions L-BFGS.
    """

    def __init__(self, n_decades: int = 5, dim: int = 4, init=None):
        super().__init__()
        self.dim = dim
        self.offdiag = nn.Parameter(torch.zeros(n_decades, dim, dim, dtype=torch.float64))
        self.log_diag = nn.Parameter(torch.zeros(n_decades, dim, dtype=torch.float64))
        self.register_buffer("mask", torch.tril(torch.ones(dim, dim, dtype=torch.float64), -1))
        self.register_buffer("scale", torch.ones(n_decades, dim, dtype=torch.float64))
        if init is not None:
            self.set_psi(init)

    def chol(self) -> torch.Tensor:
        """Cholesky factor L_d = D_d^1/2 Lt_d  (so Psi_d = L_d L_d').

        log_diag is clamped to [-30, 30] only as an overflow guard for L-BFGS line searches;
        realistic values are O(1) and Adam moves them by at most ~1e-3 per epoch.
        """
        Lt = self.offdiag * self.mask + torch.diag_embed(torch.exp(self.log_diag.clamp(-30.0, 30.0)))
        return self.scale.unsqueeze(-1) * Lt

    def forward(self) -> torch.Tensor:
        L = self.chol()
        return L @ L.transpose(-1, -2)

    @torch.no_grad()
    def set_psi(self, Psi) -> None:
        """Initialise from given (n_decades, 4, 4) or (4, 4) SPD matrices; resets the scale D."""
        Psi = torch.as_tensor(np.asarray(Psi), dtype=torch.float64)
        if Psi.dim() == 2:
            Psi = Psi.unsqueeze(0)
        d = torch.diagonal(Psi, dim1=-2, dim2=-1).clamp_min(1e-12)
        s = torch.sqrt(d)
        R = Psi / (s.unsqueeze(-1) * s.unsqueeze(-2))                  # correlation-like matrix
        R = R + 1e-10 * torch.eye(self.dim, dtype=torch.float64)       # keeps Cholesky defined
        Lt = torch.linalg.cholesky(R)
        self.scale.copy_(s)
        self.offdiag.copy_(Lt * self.mask)
        self.log_diag.copy_(torch.log(torch.diagonal(Lt, dim1=-2, dim2=-1).clamp_min(1e-12)))
