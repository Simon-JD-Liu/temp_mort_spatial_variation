"""Shared code of the first-round "information source x model complexity" experiment.

3 x 3 matrix, development pool only (2,586 counties x 5 decades; the test set is never loaded):

    inputs  : climate (8 covariates) | nonclimate (35) | all (43)
    models  : M1-ridge | M1-spline-ridge | M3 (UA-MLP, 2 x 64)

Everything else is the locked uamr pipeline (ml_meta/code/notebook/uamr): stage-1 theta / V,
the 5 EA-blocked folds and their cached CV rounds (Model 0, MMT_d), the curve-metric ridge penalty,
Psi_d by decade, Psi_cal from OOF residuals.

Design choices of this module
  * Column subsets are taken AFTER the uamr FeatureScaler (log for LOG_VARS, then z-score on the
    round's training rows). z-scoring is column-wise, so this equals standardising the subset alone.
  * M1-spline-ridge, decade d of round k: every covariate x_j (log scale for LOG_VARS) is expanded
    with R's splines::ns(x, df = 3) (2 interior knots at the training terciles, boundary knots at the
    training range, linear beyond the boundary). Knots and the column standardisation come from the
    decade's TRAINING rows of the round, i.e. what ns() would do inside each decade's regression.
    A covariate whose knots are not strictly increasing would stay linear (none in this data).
  * Ridge penalty: unchanged, (lambda_d / 2) sum_p b_p' Gbar_d b_p over all non-intercept columns.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

NOTEBOOK = Path("/path/to/research/ml_meta/code/notebook")
if str(NOTEBOOK) not in sys.path:
    sys.path.insert(0, str(NOTEBOOK))

from uamr import config as C          # noqa: E402
from uamr import cv, io_data, metareg  # noqa: E402

OUT_DIR = C.DATA_DIR / "info_complexity"      # kept results (OOF, tuning summaries, tables)
# Resumable per-run files, deleted after consolidation. Kept OUTSIDE the iCloud-synced Documents
# folder (thousands of small files would otherwise be uploaded and could be evicted mid-run).
WORK_DIR = Path(os.environ.get("UAMR_WORK_DIR", "/tmp/uamr_work")) / "ic_work"
INPUT_SETS = ("climate", "nonclimate", "all")
LAMBDAS = np.concatenate([[0.0], 10.0 ** np.arange(-7, 1.01, 0.5)])    # same grid as notebook 02b
SPLINE_DF = 3


# --------------------------------------------------------------------------------------
# Input sets
# --------------------------------------------------------------------------------------
def feature_sets(names) -> dict[str, list[str]]:
    """climate = dictionary module 'climate' (8); nonclimate = the other five modules (35)."""
    dic = pd.read_csv(C.DICT_PATH).set_index("column")
    mod = dic.loc[list(names), "module"]
    sets = {"climate": [n for n in names if mod[n] == "climate"],
            "nonclimate": [n for n in names if mod[n] != "climate"],
            "all": list(names)}
    assert [len(sets[s]) for s in INPUT_SETS] == [8, 35, 43], {s: len(v) for s, v in sets.items()}
    return sets


def set_columns(names, input_set: str) -> np.ndarray:
    """Column indices of an input set inside the 43-column covariate matrix."""
    keep = feature_sets(names)[input_set]
    return np.array([list(names).index(v) for v in keep])


# --------------------------------------------------------------------------------------
# Natural cubic spline = R splines::ns(x, df, intercept = FALSE)
# --------------------------------------------------------------------------------------
class NaturalSpline:
    """Exact port of R's splines::ns with df given and intercept = FALSE.

    fit(x)       : interior knots at quantiles (type 7) k/(df) of x, boundary knots = range(x)
    transform(x) : basis (n, df); outside the boundary knots the basis is extended linearly
                   (value + slope at the boundary), as R's predict() of an ns() term.
    Checked against R in ic_00_check_ns.py.
    """

    def __init__(self, df: int = SPLINE_DF):
        self.df = df

    def fit(self, x) -> "NaturalSpline":
        x = np.asarray(x, dtype=float)
        self.boundary = (float(x.min()), float(x.max()))
        probs = np.linspace(0.0, 1.0, self.df + 1)[1:-1]              # df - 1 interior knots
        self.knots = np.quantile(x, probs)
        allk = np.r_[self.boundary[0], self.knots, self.boundary[1]]
        self.ok = bool(np.all(np.diff(allk) > 1e-10 * max(1.0, allk[-1] - allk[0])))
        if not self.ok:
            return self
        self.t = np.sort(np.r_[[self.boundary[0]] * 4, self.knots, [self.boundary[1]] * 4])
        nb = len(self.t) - 4
        self._spl = BSpline(self.t, np.eye(nb), 3, extrapolate=True)
        const = self._spl(np.array(self.boundary), nu=2)[:, 1:]       # (2, nb - 1), intercept dropped
        self.Q, _ = np.linalg.qr(const.T, mode="complete")             # Householder QR, as R's qr()
        return self

    def transform(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        lo, hi = self.boundary
        basis = np.empty((len(x), len(self.t) - 4))
        inside = (x >= lo) & (x <= hi)
        if inside.any():
            basis[inside] = self._spl(x[inside])
        for pivot, mask in ((lo, x < lo), (hi, x > hi)):
            if mask.any():
                v = self._spl(np.array([pivot]))
                s = self._spl(np.array([pivot]), nu=1)
                basis[mask] = v + (x[mask] - pivot)[:, None] * s
        return (basis[:, 1:] @ self.Q)[:, 2:]


# --------------------------------------------------------------------------------------
# Designs of the decade-specific ridge models
# --------------------------------------------------------------------------------------
def linear_design(pool, rnd, cols, idx) -> np.ndarray:
    """Exactly notebook 02b's design (1, standardized covariates) restricted to ``cols``."""
    Z = rnd.scaler.transform_covariates(pool.X[idx])[:, cols]
    return np.hstack([np.ones((len(idx), 1)), Z])


def _model_scale(pool, idx, j) -> np.ndarray:
    x = pool.X[idx, j]
    return np.log(x) if pool.feature_names[j] in C.LOG_VARS else x


def spline_design(pool, cols, tr_idx, va_idx):
    """(Z_train, Z_val, info) for one decade of one round: ns(df = 3) of every covariate, knots and
    column standardisation from tr_idx only. info lists the covariates kept linear (if any)."""
    parts_tr, parts_va, linear = [], [], []
    for j in cols:
        xtr, xva = _model_scale(pool, tr_idx, j), _model_scale(pool, va_idx, j)
        ns = NaturalSpline().fit(xtr)
        if ns.ok:
            btr, bva = ns.transform(xtr), ns.transform(xva)
        else:
            btr, bva = xtr[:, None], xva[:, None]
            linear.append(pool.feature_names[j])
        m, s = btr.mean(axis=0), btr.std(axis=0, ddof=1)
        parts_tr.append((btr - m) / s)
        parts_va.append((bva - m) / s)
    one_tr, one_va = np.ones((len(tr_idx), 1)), np.ones((len(va_idx), 1))
    return np.hstack([one_tr, *parts_tr]), np.hstack([one_va, *parts_va]), {"linear": linear}


def decade_rows(rnd, pool, d):
    tr = rnd.train_idx[pool.decade[rnd.train_idx] == d]
    va = rnd.val_idx[pool.decade[rnd.val_idx] == d]
    return tr, va


# --------------------------------------------------------------------------------------
# Network inputs restricted to an input set
# --------------------------------------------------------------------------------------
def subset_round(rnd, cols):
    """Round whose network inputs are the chosen covariates + the 5 decade one-hot columns."""
    import torch
    n_cov = rnd.train.x.shape[1] - C.N_DECADES
    assert n_cov == 43
    keep_t = torch.as_tensor(np.r_[cols, np.arange(n_cov, n_cov + C.N_DECADES)], dtype=torch.long)
    train = replace(rnd.train, x=rnd.train.x[:, keep_t].contiguous())
    val = None if rnd.val is None else replace(rnd.val, x=rnd.val.x[:, keep_t].contiguous())
    return replace(rnd, train=train, val=val)


def load_pool_and_rounds():
    pool = io_data.load_pool()
    rounds = cv.build_all_rounds(pool, use_cache=True)
    return pool, rounds
