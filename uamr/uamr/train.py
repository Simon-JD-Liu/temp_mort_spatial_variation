"""Full-batch training of Model 2 (kind='mlp'), Model 3 (kind='uamlp') and M3-linear
(kind='uamlp' with cfg.depth == 0).

Protocol (agreed plan, section 6, confirmed 2026-11-13):
  * full batch, Adam, cosine annealing lr_max -> lr_min over a FIXED 1000 epochs
  * NO early stopping: the reported model is always the one after the last epoch;
    the best validation epoch is recorded as a DIAGNOSTIC only
  * explicit L2 penalty  l2 * sum ||W||^2  on weight matrices (biases and Psi excluded)
  * Model 3 warm-up: Psi frozen at Psi_null for the first ``warmup`` epochs

Data losses
  kind='mlp'   : mean_i r_i' G_i r_i  (curve MSE, ignores V). For the TRAINING OBJECTIVE it is
                 divided by s2 = the same MSE of the median-curve predictor on the training rows,
                 so the objective starts near 1. Reason: the raw MSE (~2e4 ER points^2) makes the
                 data gradient ~1e4 times that of the NLL, which would switch the shared L2 grid
                 off for Model 2. s2 is a constant of the training rows only; the recorded /
                 reported losses stay in raw ER points^2.
  kind='uamlp' : mean_i NLL(r_i ; V_i + Psi_d(i))   (uncertainty-aware)

Recorded every 5 epochs up to epoch 100, then every 10 (evaluation mode, no penalty):
  train_loss, val_loss          the model's own data loss (raw units)
  val_nll_common                validation NLL of the model's mean with a FIXED Psi (the round's
                                Psi_null) - a common yardstick for Model 2 and Model 3
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from . import config as C
from .config import MLPConfig
from .likelihood import PsiByDecade, curve_mse_rows, gaussian_nll_rows
from .models import MLP, LinearByDecade

T64 = torch.float64


@dataclass
class TensorData:
    """Model-ready tensors for a set of rows."""
    x: torch.Tensor        # (n, 48) standardized inputs (float32)
    d: torch.Tensor        # (n,) decade index (long)
    theta: torch.Tensor    # (n, 4) targets
    V: torch.Tensor        # (n, 4, 4) first-stage covariance
    G: torch.Tensor        # (n, 4, 4) curve metric (own support, MMT reference)

    def __len__(self):
        return self.x.shape[0]


def to_tensors(x, decade, theta, V, G) -> TensorData:
    # inputs are stored in float32 (the network precision); everything else in float64
    return TensorData(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(decade, dtype=torch.long),
                      torch.as_tensor(theta, dtype=T64), torch.as_tensor(V, dtype=T64),
                      torch.as_tensor(G, dtype=T64))


def build_model(cfg: MLPConfig, train: TensorData):
    """depth >= 1: MLP (Models 2, 3);  depth == 0: decade-specific linear layer (M3-linear)."""
    theta = train.theta.numpy()
    if cfg.depth == 0:
        return LinearByDecade(train.x.shape[1], C.N_DECADES, theta)
    return MLP(train.x.shape[1], cfg.depth, cfg.width, cfg.dropout, theta)


def data_loss(kind: str, model, psi: PsiByDecade | None, data: TensorData) -> torch.Tensor:
    """Mean data loss in raw units (no penalty, no normalisation)."""
    r = data.theta - model(data.x)
    if kind == "mlp":
        return curve_mse_rows(r, data.G).mean()
    A = data.V + psi()[data.d]
    return gaussian_nll_rows(r, A).mean()


def nll_fixed_psi(model, data: TensorData, psi_fixed: torch.Tensor) -> torch.Tensor:
    """Mean NLL of the model's mean with a fixed (n_decades, 4, 4) Psi."""
    r = data.theta - model(data.x)
    return gaussian_nll_rows(r, data.V + psi_fixed[data.d]).mean()


def eval_epochs(epochs: int) -> set[int]:
    """1, every 5 up to 100, then every 10, and the last epoch."""
    return {1, epochs} | set(range(5, min(100, epochs) + 1, 5)) | set(range(110, epochs + 1, 10))


def train_mlp(kind: str, cfg: MLPConfig, train: TensorData, val: TensorData | None = None,
              psi_init: np.ndarray | None = None, psi_common: np.ndarray | None = None,
              seed: int = 0, n_threads: int | None = None):
    """Train one network. Returns (model, psi or None, history DataFrame, seconds).

    psi_init   : Model 3 only - Psi_null of Model 0 on the same training rows (warm-up value)
    psi_common : optional fixed Psi for the common-yardstick validation NLL (the round's Psi_null)
    """
    assert kind in ("mlp", "uamlp")
    if n_threads is not None:
        torch.set_num_threads(n_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_model(cfg, train)
    groups = [{"params": list(model.parameters())}]
    psi = None
    if kind == "uamlp":
        if psi_init is None:
            raise ValueError("Model 3 needs psi_init (Psi_null of Model 0 on the same training rows)")
        psi = PsiByDecade(n_decades=int(psi_init.shape[0]), init=psi_init)
        groups.append({"params": list(psi.parameters())})
    opt = torch.optim.Adam(groups, lr=cfg.lr_max)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr_min)
    weights = model.weight_matrices()
    P_common = None if psi_common is None else torch.as_tensor(np.asarray(psi_common), dtype=T64)

    # Model 2: objective = MSE / s2, s2 = MSE of the median-curve predictor on the training rows
    if kind == "mlp":
        with torch.no_grad():
            s2 = float(curve_mse_rows(train.theta - model.out_shift, train.G).mean())
    else:
        s2 = 1.0

    record = eval_epochs(cfg.epochs)
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = data_loss(kind, model, psi, train) / s2 + cfg.l2 * sum((w * w).sum() for w in weights)
        loss.backward()
        if psi is not None and epoch <= cfg.warmup:
            for p in psi.parameters():           # warm-up: Adam skips params whose grad is None
                p.grad = None
        lr_now = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()

        if epoch in record:
            model.eval()
            with torch.no_grad():
                row = {"epoch": epoch, "lr": lr_now, "train_loss": float(data_loss(kind, model, psi, train)),
                       "penalized_objective": float(loss.detach())}
                if val is not None:
                    row["val_loss"] = float(data_loss(kind, model, psi, val))
                    if P_common is not None:
                        row["val_nll_common"] = float(nll_fixed_psi(model, val, P_common))
            history.append(row)
    seconds = time.perf_counter() - t0
    model.eval()
    return model, psi, pd.DataFrame(history), seconds


@torch.no_grad()
def predict(model, data: TensorData) -> np.ndarray:
    model.eval()
    return model(data.x).numpy()
