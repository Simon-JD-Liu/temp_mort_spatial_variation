"""Maximum-likelihood multivariate random-effects meta-regression (Models 0 and 1),
and Psi estimation for FIXED residuals (calibration, Psi_test).

Model, fitted separately for each decade:
    theta_hat_i = B' z_i + u_i + e_i,   u_i ~ N(0, Psi),  e_i ~ N(0, V_i)
    Model 0 : z_i = (1)                    -> B is 1 x 4  (decade mean curve)
    Model 1 : z_i = (1, x_i), x_i = 43 standardized covariates -> B is 44 x 4
    fixed   : no z (mean fixed at 0)       -> only Psi, for residuals r_i = theta_i - mu_i

For a given Psi the optimal B is the GLS solution (closed form), so we maximise the
PROFILE likelihood over Psi only (L-BFGS on the Cholesky factor of Psi). This is the
same likelihood as R mixmeta(method = "ml"); with the mean fixed at zero, ML = REML.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .likelihood import PsiByDecade, gaussian_nll_rows

T64 = torch.float64


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=T64)


def ridge_penalty_matrix(q: int, Gbar: torch.Tensor) -> torch.Tensor:
    """Block-diagonal penalty P with Gbar on every slope block (p = 1..q-1), 0 for the intercept.

    beta' P beta = sum_{p>=1} b_p' Gbar b_p = sum_p (integrated squared effect of covariate p
    on the ER curve), i.e. the ridge penalty lives in the curve metric, not in raw polynomial
    coefficients (basis-invariant, as the q = R theta space of the R group LASSO).
    """
    p = Gbar.shape[0]
    P = torch.zeros(q * p, q * p, dtype=T64)
    for j in range(1, q):
        P[j * p:(j + 1) * p, j * p:(j + 1) * p] = Gbar
    return P


def gls_coefficients(theta: torch.Tensor, A: torch.Tensor, Z: torch.Tensor,
                     ridge: float = 0.0, P: torch.Tensor | None = None) -> torch.Tensor:
    """(Penalised) GLS solution B (q, 4) of theta_i ~ N(B' z_i, A_i).

    Minimises (1/2n) sum_i r_i' W_i r_i + (ridge/2) beta' P beta, W_i = A_i^-1, beta[(p,k)] = B[p,k]:
        ((1/n) N + ridge P) beta = (1/n) rhs,
        N[(p,k),(p',k')] = sum_i z_ip W_i[k,k'] z_ip',  rhs[(p,k)] = sum_i z_ip (W_i theta_i)[k].
    ridge = 0 gives the ordinary ML/GLS solution.
    """
    n, q, p = Z.shape[0], Z.shape[1], theta.shape[1]
    W = torch.cholesky_inverse(torch.linalg.cholesky(A))
    Wt = torch.einsum("nkl,nl->nk", W, theta)
    N = torch.einsum("np,nkl,nq->pkql", Z, W, Z).reshape(q * p, q * p) / n
    rhs = torch.einsum("np,nk->pk", Z, Wt).reshape(q * p) / n
    if ridge > 0:
        N = N + ridge * P
    return torch.linalg.solve(N, rhs).reshape(q, p)


def moment_psi(resid: np.ndarray, V: np.ndarray, floor_frac: float = 1e-3) -> np.ndarray:
    """Method-of-moments start value: cov(resid) - mean(V), eigenvalues floored to be PD."""
    S = np.cov(resid, rowvar=False) - V.mean(axis=0)
    w, U = np.linalg.eigh((S + S.T) / 2)
    floor = floor_frac * max(np.abs(np.diag(np.cov(resid, rowvar=False))).mean(), 1e-12)
    return (U * np.maximum(w, floor)) @ U.T


@dataclass
class DecadeFit:
    B: np.ndarray | None        # (q, 4) mean coefficients, None if the mean is fixed at 0
    Psi: np.ndarray             # (4, 4)
    nll_mean: float             # mean (unpenalised) NLL per row at the optimum
    grad_norm: float            # gradient norm w.r.t. the Psi parameters at the end
    n_iter: int
    n: int
    ridge: float = 0.0


def fit_decade(theta, V, Z=None, psi_init=None, max_rounds: int = 30, tol: float = 1e-11,
               ridge: float = 0.0, Gbar=None) -> DecadeFit:
    """ML fit for ONE decade. theta (n,4), V (n,4,4), Z (n,q) or None (mean fixed at 0).

    ridge > 0 (needs Gbar, the decade's curve metric): penalised ML with penalty
    (ridge/2) sum_{p>=1} b_p' Gbar b_p on the slopes; the intercept is not penalised.
    Psi is then estimated by maximising the penalised profile likelihood.
    """
    theta_t, V_t = _t(theta), _t(V)
    Z_t = None if Z is None else _t(Z)
    P = None
    if ridge > 0:
        if Z is None or Gbar is None:
            raise ValueError("ridge needs a design Z and the curve metric Gbar")
        P = ridge_penalty_matrix(Z_t.shape[1], _t(Gbar))
    if psi_init is None:
        if Z is None:
            resid = np.asarray(theta)
        else:
            B0, *_ = np.linalg.lstsq(np.asarray(Z), np.asarray(theta), rcond=None)
            resid = np.asarray(theta) - np.asarray(Z) @ B0
        psi_init = moment_psi(resid, np.asarray(V))
    psi = PsiByDecade(n_decades=1, init=psi_init)

    def objective(penalised: bool = True):
        Psi = psi()[0]
        A = V_t + Psi
        if Z_t is None:
            return gaussian_nll_rows(theta_t, A).mean()
        B = gls_coefficients(theta_t, A, Z_t, ridge, P)
        nll = gaussian_nll_rows(theta_t - Z_t @ B, A).mean()
        if ridge > 0 and penalised:
            beta = B.reshape(-1)
            nll = nll + 0.5 * ridge * beta @ P @ beta
        return nll

    opt = torch.optim.LBFGS(psi.parameters(), lr=1.0, max_iter=200, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    # Safeguard: near the optimum the likelihood can be almost flat in one Psi direction; the
    # quasi-Newton curvature then degenerates and one step can overflow Psi (observed for the
    # 2000s, round 2, ridge 1e-5: log_diag jumped from -2.7 to 2005 after convergence).
    # We therefore keep the best parameters seen, stop on any numerical failure, and restore them.
    best = {"loss": np.inf, "state": [p.detach().clone() for p in psi.parameters()]}

    def closure():
        opt.zero_grad()
        loss = objective()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite objective")
        loss.backward()
        value = float(loss.detach())
        if value < best["loss"]:
            best["loss"] = value
            best["state"] = [p.detach().clone() for p in psi.parameters()]
        return loss

    prev = np.inf
    for _ in range(max_rounds):
        try:
            loss = float(opt.step(closure).detach())
        except (RuntimeError, FloatingPointError):      # torch.linalg.LinAlgError is a RuntimeError
            break
        if abs(prev - loss) <= tol * max(1.0, abs(loss)):
            break
        prev = loss
    with torch.no_grad():                                 # restore the best point
        for p, s in zip(psi.parameters(), best["state"]):
            p.copy_(s)
    n_iter = int(opt.state[opt._params[0]].get("n_iter", 0))   # cumulative L-BFGS iterations

    # final state: value, gradient norm and coefficients
    opt.zero_grad()
    loss = objective()
    loss.backward()
    gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in psi.parameters())))
    with torch.no_grad():
        Psi = psi()[0]
        B = None if Z_t is None else gls_coefficients(theta_t, V_t + Psi, Z_t, ridge, P).numpy()
        nll_data = float(objective(penalised=False))
    return DecadeFit(B=B, Psi=Psi.detach().numpy(), nll_mean=nll_data, grad_norm=gnorm,
                     n_iter=n_iter, n=len(theta), ridge=ridge)


def fit_by_decade(theta, V, decade, Z=None, psi_init=None, n_decades: int = 5,
                  ridge=0.0, Gbar=None) -> list[DecadeFit]:
    """Fit every decade separately (no shared parameters across decades).

    psi_init : optional (n_decades, 4, 4) start values (e.g. Model 0's Psi for Model 1)
    ridge    : scalar or length-n_decades sequence (ridge per decade); Gbar (n_decades, 4, 4)
    """
    ridge = np.broadcast_to(np.asarray(ridge, dtype=float), (n_decades,))
    fits = []
    for d in range(n_decades):
        m = decade == d
        fits.append(fit_decade(theta[m], V[m], None if Z is None else Z[m],
                               None if psi_init is None else psi_init[d],
                               ridge=float(ridge[d]), Gbar=None if Gbar is None else Gbar[d]))
    return fits


def predict_by_decade(fits: list[DecadeFit], decade, Z) -> np.ndarray:
    """Mean prediction mu_i = B_d(i)' z_i  (n, 4)."""
    mu = np.empty((len(decade), 4))
    for d, f in enumerate(fits):
        m = decade == d
        mu[m] = Z[m] @ f.B
    return mu


def psi_stack(fits: list[DecadeFit]) -> np.ndarray:
    return np.stack([f.Psi for f in fits])


def fit_psi_fixed_mean(resid, V, decade, n_decades: int = 5) -> np.ndarray:
    """Psi_d from FIXED residuals (mean 0): r_i ~ N(0, V_i + Psi_d). Returns (n_decades, 4, 4).

    Used for Psi_cal (OOF residuals), Psi_test (test residuals) and the post-hoc
    Psi_train of the unweighted MLP. Equivalent to mixmeta(r ~ 0, S = V); ML = REML here.
    """
    return psi_stack(fit_by_decade(resid, V, decade, Z=None, n_decades=n_decades))


def nll_rows(theta, mu, V, Psi_by_decade, decade) -> np.ndarray:
    """Per-row Gaussian NLL with A_i = V_i + Psi_d(i)  (numpy in, numpy out)."""
    A = _t(V) + _t(Psi_by_decade)[torch.as_tensor(decade)]
    with torch.no_grad():
        return gaussian_nll_rows(_t(theta) - _t(mu), A).numpy()
