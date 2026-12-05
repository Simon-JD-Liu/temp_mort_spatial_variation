"""Final networks: fits on the WHOLE development pool (round 0) and seed ensembles.

Agreed 2026-11-13:
  * The configuration of each network model is fixed by tuning (config.FINAL_M3, FINAL_M2,
    FINAL_M3LIN). Choosing ONE vs FIVE trained networks of that configuration is a separate choice.
  * Main result = ENSEMBLE of the networks trained with config.FINAL_SEEDS:
        theta_ens(x, d) = mean_s g_phi_s(x, d)
    Psi_cal of the ensemble is estimated from the ensemble's OOF residuals (NOT the average of the
    single networks' Psi). Psi_train of the ensemble (sensitivity only) is estimated post hoc from
    the ensemble's residuals on the whole pool.
  * Single networks are reported as a distribution over the same seeds (seed 0 if one is needed).
  * M3-linear is a control with negligible seed variation: one seed (0).

Files: RUNS_DIR/final/<name>_seed<s>.pt  (state_dict, learned Psi for Model 3, history, config id)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import config as C
from .cv import build_round
from .io_data import load_pool
from .train import TensorData, build_model, predict, train_mlp

FINAL_DIR = C.RUNS_DIR / "final"


def all_configs() -> dict:
    """Every configuration that tuning may have selected: config_id -> MLPConfig."""
    cfgs = C.make_grid() + C.make_m3_extension() + C.make_m2_extension() + C.make_linear_grid()
    return {c.config_id: c for c in cfgs}


def cfg_from_id(config_id: str) -> C.MLPConfig:
    return all_configs()[config_id]


# --------------------------------------------------------------------------------------
# Training on the whole pool (parallel, cached)
# --------------------------------------------------------------------------------------
_WORKER_R0 = None


def _worker_init_final(n_threads: int = 1):
    torch.set_num_threads(n_threads)
    global _WORKER_R0
    _WORKER_R0 = build_round(load_pool(), 0, use_cache=True)


def _final_task(task):
    kind, cfg, seed, path = task
    r0 = _WORKER_R0
    model, psi, hist, sec = train_mlp(kind, cfg, r0.train, None,
                                      psi_init=r0.psi_null if kind == "uamlp" else None, seed=seed)
    torch.save({"kind": kind, "config_id": cfg.config_id, "seed": seed, "seconds": sec,
                "state_dict": model.state_dict(),
                "psi": None if psi is None else psi().detach().numpy(), "history": hist}, path)
    return str(path)


def final_fits(kind: str, cfg: C.MLPConfig, name: str, seeds=C.FINAL_SEEDS, n_workers: int = 2,
               use_cache: bool = True) -> list[Path]:
    """Train (or reuse) one network per seed on the whole development pool; returns the file paths.
    The same 1000-epoch schedule as in tuning; the model after the last epoch is saved."""
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FINAL_DIR / f"{name}_seed{s}.pt" for s in seeds]
    todo = []
    for s, p in zip(seeds, paths):
        if use_cache and p.exists():
            ck = torch.load(p, weights_only=False)
            assert ck["config_id"] == cfg.config_id, f"{p} was trained with {ck['config_id']}"
        else:
            todo.append((kind, cfg, s, p))
    if todo:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(n_workers, len(todo)), initializer=_worker_init_final) as pool:
            pool.map(_final_task, todo, chunksize=1)
    return paths


def load_final(path, r0) -> tuple[torch.nn.Module, np.ndarray | None, dict]:
    """Rebuild a saved network (architecture from its config id) -> (model in eval mode, Psi, checkpoint)."""
    ck = torch.load(path, weights_only=False)
    model = build_model(cfg_from_id(ck["config_id"]), r0.train)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["psi"], ck


def predict_each(paths, r0, data: TensorData) -> np.ndarray:
    """Predictions of every saved network on ``data``: (n_networks, n, 4)."""
    return np.stack([predict(load_final(p, r0)[0], data) for p in paths])
