"""Shared code of the remote-sensing (Landsat + frozen Prithvi) round, LOCAL side.

Design (agreed plan, 2026-12-02/03; development pool only, the test set is never loaded):
  * decades 1990s, 2000s, 2010s; rows = development-pool county-decades that are image-eligible
    (>= MIN_USABLE usable patches in BOTH seasons); the same rows for every model;
  * the locked uamr pipeline: stage-1 theta / V, the 5 EA-blocked folds, each round's cached
    Model 0 / MMT_d, Psi_d by decade, Gaussian NLL with V_i + Psi_d;
  * four M3 arms: climate (8) | climate + RS | all (43) | all + RS;
  * RS inputs: unprojected county-decade-season Prithvi embeddings (768 per season, from Sherlock).
    Inside each CV round, using ONLY the round's training rows: centre each season's embedding
    within decade (removes the Landsat 5 / 8 level shift, which the decade one-hot absorbs anyway),
    scale by the training SD, PCA, keep k components per season (k is tuned: 8 / 16 / 32), and
    z-score the scores with the training SDs. Validation rows are transformed with the same fit.
Nothing here prints row-level theta, V or predictions; only aggregates leave the scripts.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

NOTEBOOK = Path("/path/to/research/ml_meta/code/notebook")
IC = Path("/path/to/research/ml_meta/code/info_complexity")
for p in (NOTEBOOK, IC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from uamr import config as C            # noqa: E402
from uamr import cv, io_data, metareg    # noqa: E402
import ic_common as I                    # noqa: E402

IMAGES = Path("/path/to/research/ml_meta/images")
OUT_DIR = IMAGES / "data"                        # kept results
FIG_DIR = IMAGES / "figs"
EMB_PATH = OUT_DIR / "county_decade_season_emb.parquet"   # transferred from Oak (full_v1)
# resumable per-run files: outside iCloud, deleted after consolidation
WORK_DIR = Path(os.environ.get("UAMR_WORK_DIR", "/tmp/uamr_work")) / "rs_work"

KEEP_DECADES = (2, 3, 4)                         # indices into C.DECADES: 1990s, 2000s, 2010s
MIN_USABLE = 8                                    # of 16 main patches, per season
ARMS = ("climate", "climate_rs", "all", "all_rs")
PCA_K = (8, 16, 32)
SEASONS = ("summer", "winter")


def base_set(arm: str) -> str:
    return arm.replace("_rs", "")


def uses_rs(arm: str) -> bool:
    return arm.endswith("_rs")


def load_embeddings(pool):
    """(E: dict season -> (n_pool, 768) float32 with NaN where missing, eligible: bool (n_pool,))."""
    emb = pd.read_parquet(EMB_PATH)
    cols = [c for c in emb.columns if c.startswith("e") and c[1:].isdigit()]
    key = pd.DataFrame({"fips": pool.fips, "decade": np.asarray(C.DECADES)[pool.decade]})
    E, ok = {}, np.ones(len(pool), bool)
    for s in SEASONS:
        m = key.merge(emb[emb.season == s], on=["fips", "decade"], how="left", validate="one_to_one")
        E[s] = m[cols].to_numpy(np.float32)
        ok &= (m["n_usable"].fillna(0).to_numpy() >= MIN_USABLE) & np.isfinite(E[s]).all(1)
    return E, ok


def analysis_rows(pool, eligible=None) -> np.ndarray:
    """Boolean mask: kept decades (and image-eligible rows when `eligible` is given)."""
    m = np.isin(pool.decade, KEEP_DECADES)
    return m if eligible is None else m & eligible


class RSFeatures:
    """Fold-fitted embedding -> PCA scores (per season), fitted on training rows only."""

    def __init__(self, k: int):
        self.k = k

    def fit(self, E: dict, decade: np.ndarray, idx: np.ndarray):
        self.par = {}
        for s in SEASONS:
            X = E[s][idx].astype(np.float64)
            d = decade[idx]
            mu_d = {int(dd): X[d == dd].mean(0) for dd in np.unique(d)}
            Xc = X - np.stack([mu_d[int(dd)] for dd in d])
            sd = Xc.std(0)
            sd[sd == 0] = 1.0
            Z = Xc / sd
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            W = Vt[: self.k].T
            score_sd = (Z @ W).std(0)
            self.par[s] = (mu_d, sd, W, score_sd)
        return self

    def transform(self, E: dict, decade: np.ndarray, idx: np.ndarray) -> np.ndarray:
        out = []
        for s in SEASONS:
            mu_d, sd, W, score_sd = self.par[s]
            X = E[s][idx].astype(np.float64)
            Xc = X - np.stack([mu_d[int(dd)] for dd in decade[idx]])
            out.append(((Xc / sd) @ W) / score_sd)
        return np.concatenate(out, axis=1).astype(np.float32)


def round_for_arm(rnd, pool, arm: str, rows_mask: np.ndarray, E=None, k: int | None = None):
    """Round restricted to `rows_mask` with the arm's inputs:
    [chosen covariates (uamr-scaled) | RS PCA scores (2k) | decade one-hot]."""
    import torch
    tr = rnd.train_idx[rows_mask[rnd.train_idx]]
    va = rnd.val_idx[rows_mask[rnd.val_idx]]
    keep_tr = torch.as_tensor(np.flatnonzero(rows_mask[rnd.train_idx]), dtype=torch.long)
    keep_va = torch.as_tensor(np.flatnonzero(rows_mask[rnd.val_idx]), dtype=torch.long)
    n_cov = rnd.train.x.shape[1] - C.N_DECADES
    cols = I.set_columns(pool.feature_names, base_set(arm))

    def build(data, keep, idx, rs):
        x = data.x[keep]
        parts = [x[:, torch.as_tensor(cols, dtype=torch.long)]]
        if rs is not None:
            parts.append(torch.as_tensor(rs))
        parts.append(x[:, n_cov:])
        return replace(data, x=torch.cat(parts, 1).contiguous(), d=data.d[keep], theta=data.theta[keep],
                       V=data.V[keep], G=data.G[keep])

    rs_tr = rs_va = None
    if uses_rs(arm):
        f = RSFeatures(k).fit(E, pool.decade, tr)
        rs_tr, rs_va = f.transform(E, pool.decade, tr), f.transform(E, pool.decade, va)
    train = build(rnd.train, keep_tr, tr, rs_tr)
    val = build(rnd.val, keep_va, va, rs_va)
    return replace(rnd, train_idx=tr, val_idx=va, train=train, val=val)


def grid():
    """Agreed small grid: depth {1,2} x width {32,64} x dropout {0.2,0.3} x L2 {1e-5,1e-4,1e-3},
    lr 3e-3, 1000 epochs (locked training protocol)."""
    out = {}
    for depth in (1, 2):
        for width in (32, 64):
            for p in (0.2, 0.3):
                for l2 in (1e-5, 1e-4, 1e-3):
                    c = C.MLPConfig(depth=depth, width=width, dropout=p, l2=l2, lr_max=3e-3, epochs=1000)
                    out[c.config_id] = c
    assert len(out) == 24
    return out


def configs_for(arm: str):
    """(config_id, k) pairs of an arm; k = 0 for tabular arms."""
    g = grid()
    return [(c, k) for c in g for k in (PCA_K if uses_rs(arm) else (0,))]
