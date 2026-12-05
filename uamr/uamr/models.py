"""Mean-function network shared by Model 2 (unweighted MLP) and Model 3 (UA-MLP).

    x (48 inputs) -> [Linear -> GELU -> Dropout] x depth -> Linear(4) -> affine output

The last affine step  theta = shift + scale * head(h)  only puts the outputs on the
scale of the targets (ER units) so that optimisation starts well conditioned. It
uses ROBUST training-set statistics (median, IQR/1.349) because theta_ER has very
heavy tails (tiny counties). It does not change any loss.

Initialisation: He (Kaiming-normal) for hidden layers, Xavier-normal with gain 0.1 for
the head (so initial predictions sit near the median curve), zero biases. Weights are
never initialised at zero.

Precision: the network body runs in float32 (exact GELU in float64 made one training
step ~2.7x slower in the benchmark); its output is cast to float64 BEFORE the output
affine step, so residuals, V + Psi, Cholesky and all losses stay in float64.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in: int, depth: int, width: int, dropout: float,
                 theta_train: np.ndarray, n_out: int = 4):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            lin = nn.Linear(d, width, dtype=torch.float32)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.GELU(), nn.Dropout(dropout)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out, dtype=torch.float32)
        nn.init.xavier_normal_(self.head.weight, gain=0.1)
        nn.init.zeros_(self.head.bias)
        med = np.median(theta_train, axis=0)
        iqr = np.subtract(*np.percentile(theta_train, [75, 25], axis=0)) / 1.349
        self.register_buffer("out_shift", torch.as_tensor(med, dtype=torch.float64))
        self.register_buffer("out_scale", torch.as_tensor(np.maximum(iqr, 1e-8), dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.head(self.body(x.to(torch.float32)))        # float32 network
        return self.out_shift + self.out_scale * h.to(torch.float64)   # float64 from here on

    def weight_matrices(self) -> list[torch.Tensor]:
        """Weights that receive the L2 penalty (all Linear weights; biases excluded)."""
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]


class LinearByDecade(nn.Module):
    """M3-linear: decade-specific linear mean function, mu_i = shift + scale * (b_d + B_d' x_i).

    This is the functional form of Model 1 (every decade has its own intercept and 43 slopes,
    i.e. full decade x X interactions), but it is trained with exactly the Model 3 pipeline
    (uncertainty-aware NLL, learned Psi, Adam, L2 on the slopes, 1000 epochs). Comparing M3 with
    M3-linear therefore isolates the nonlinearity / interactions of the MLP.

    The input is the usual 48-column x (43 standardized covariates + 5 decade one-hot columns);
    the one-hot block selects the decade's coefficients.
    """

    def __init__(self, n_in: int, n_decades: int, theta_train: np.ndarray, n_out: int = 4):
        super().__init__()
        self.n_cov = n_in - n_decades
        self.B = nn.Parameter(torch.empty(n_decades, self.n_cov, n_out, dtype=torch.float32))
        nn.init.normal_(self.B, std=0.1 / np.sqrt(self.n_cov))      # small, non-zero
        self.b = nn.Parameter(torch.zeros(n_decades, n_out, dtype=torch.float32))
        med = np.median(theta_train, axis=0)
        iqr = np.subtract(*np.percentile(theta_train, [75, 25], axis=0)) / 1.349
        self.register_buffer("out_shift", torch.as_tensor(med, dtype=torch.float64))
        self.register_buffer("out_scale", torch.as_tensor(np.maximum(iqr, 1e-8), dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        X, onehot = x[:, : self.n_cov], x[:, self.n_cov:]
        lin = torch.einsum("nd,np,dpk->nk", onehot, X, self.B) + onehot @ self.b
        return self.out_shift + self.out_scale * lin.to(torch.float64)

    def weight_matrices(self) -> list[torch.Tensor]:
        return [self.B]                       # L2 on the slopes only (intercepts unpenalized)
